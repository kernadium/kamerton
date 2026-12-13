"""Live requested-BF16/F32-accumulation and two-input staging gate for exported IREE training."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Never

import numpy as np
import pytest
from kamerton_canonical.configuration import parse_configuration, validate_configuration
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_test_support.graph_qualification import (
    ScenarioPhaseContext,
    assert_graph_phase_roles,
    judge_scenario_graph_phase,
    load_scenario_case_bundle,
    scenario_forward_name,
)
from numpy.typing import NDArray
from runner.test_runner_cli import (
    test_should_publish_capabilities_over_protocol_cli_when_cpu_route_runs as _run_cpu_cap_test,
)

from engine.qualification import jax_exported_qualification_support
from engine.qualification.jax_exported_qualification_support import (
    CPU_ROUTE,
    GPU_ROUTE,
    _decode_pack_map,
    _record_to_array,
    export_scenario_stablehlo_bundle,
    iree_route_runtime,
)
from engine.qualification.test_jax_exported_resident_session import _pack_graph_records
from kamerton_iree._internal import iree_hal_api
from kamerton_iree._internal.iree_runtime_api import runtime_api
from kamerton_iree.engine.jax_exported import (
    ExportedResidentSession,
    ExportedScenarioManifest,
    ExportedSessionInputs,
    execute_exported_graph,
    execute_exported_optimizer_step,
)
from kamerton_iree.kernels import execution_target, runtime_owner
from kamerton_iree.kernels.route_evidence import IreeRouteEvidence

SOURCE_ROOT = Path(__file__).resolve().parents[6]
_BF16_F32_SIGNATURE = re.compile(
    r":\s*\(tensor<[^>]+xbf16>,\s*tensor<[^>]+xbf16>\)\s*->\s*tensor<[^>]+xf32>\s*$"
)
_EXPECTED_ROUTE_DEVICE: Mapping[str, tuple[str, str]] = {
    "iree_hip": ("hip", "hip"),
    "iree_local_task": ("local-task", "local"),
}


@dataclass(frozen=True, slots=True)
class _TrainingGateFixture:
    manifest: ExportedScenarioManifest
    phase: ScenarioPhaseContext
    block_count: int
    parameters: dict[str, NDArray[Any]]
    optimizer_state: dict[str, NDArray[Any]]
    cohort_activity: NDArray[Any]
    input_a: NDArray[Any]
    target_a: NDArray[Any]


def _forbid_host_import(monkeypatch: pytest.MonkeyPatch) -> None:
    device_array_cls = runtime_api().device_array_type

    def _forbidden(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("forbidden IREE host-import read path called")

    for method in ("to_host", "_copy_to_host", "_transfer_to_host", "__array__"):
        monkeypatch.setattr(device_array_cls, method, _forbidden)


@contextmanager
def _staging_route_runtime(
    route: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    _forbid_host_import(monkeypatch)
    if route is CPU_ROUTE:
        monkeypatch.setattr(iree_hal_api, "_buffer_is_host_mappable", lambda *_args: False)
    with iree_route_runtime(route):
        yield


def _assert_route_receipts(route: Mapping[str, str], routes: Sequence[IreeRouteEvidence]) -> None:
    provider_id = route["provider_id"]
    expected_driver, expected_target = _EXPECTED_ROUTE_DEVICE[provider_id]
    assert [item.numeric_route for item in routes] == [
        "jax_exported_stablehlo_bf16_forward",
        "jax_exported_stablehlo_bf16_backward",
    ]
    for receipt in routes:
        assert receipt.hal_driver == expected_driver
        assert receipt.compiler_target_device == expected_target
        if provider_id == "iree_hip":
            assert receipt.rocm_version != execution_target.ROCM_NOT_USED
            assert receipt.target_architecture != "host"
        else:
            assert receipt.rocm_version == execution_target.ROCM_NOT_USED
            assert receipt.target_architecture == "host"


def _assert_bf16_dot_and_f32_accumulator_mode(
    manifest: ExportedScenarioManifest, block_count: int
) -> None:
    assert manifest.compute_dtype == "bf16"
    assert manifest.backward is not None
    expected_forward_dots = 2 + 3 * block_count
    for spec, expected_count in (
        (manifest.forward, expected_forward_dots),
        (manifest.backward, 2 * expected_forward_dots),
    ):
        dot_lines = [line.strip() for line in spec.mlir_text.splitlines() if "dot_general" in line]
        assert len(dot_lines) == expected_count
        for line in dot_lines:
            assert "lhs_precision_type = bf16" in line
            assert "rhs_precision_type = bf16" in line
            assert "accumulation_type = f32" in line
            assert "allow_imprecise_accumulation = false" in line
            assert _BF16_F32_SIGNATURE.search(line) is not None


def _decode_tensor_arrays(
    payload: bytes, *, skip: frozenset[str] = frozenset()
) -> dict[str, NDArray[Any]]:
    return {
        name: _record_to_array(record)
        for name, record in _decode_pack_map(payload).items()
        if name not in skip
    }


def _load_2a_fixture(tmp_path: Path) -> _TrainingGateFixture:
    manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "2a", tmp_path / "2a")
    bundle = load_scenario_case_bundle(SOURCE_ROOT, "2a")
    cfg = bundle.configuration_bytes
    model_cfg = validate_configuration(
        parse_configuration(
            cfg, expected_byte_count=len(cfg), expected_sha256=hashlib.sha256(cfg).hexdigest()
        )
    ).model_configuration
    phase = bundle.phases[0]
    freeze_raw = phase.read(f"{phase.phase_id}_freeze_selection")
    frozen_ordinals = decode_frozen_cohort_ordinals(
        decode_freeze_selection_json(
            model_cfg,
            freeze_raw,
            expected_byte_count=len(freeze_raw),
            expected_sha256=hashlib.sha256(freeze_raw).hexdigest(),
        ).update_cohort_ordinals,
        model_cfg,
    )
    assert manifest.cohort_count is not None
    activity = np.fromiter(
        (0 if idx in frozen_ordinals else 1 for idx in range(manifest.cohort_count)),
        dtype=np.uint8,
        count=manifest.cohort_count,
    )
    return _TrainingGateFixture(
        manifest=manifest,
        phase=phase,
        block_count=model_cfg.block_count,
        parameters=_decode_tensor_arrays(phase.starting_parameters_bytes()),
        optimizer_state=_decode_tensor_arrays(
            phase.read(f"{phase.phase_id}_starting_optimizer_state_tensorpack"),
            skip=frozenset({"optimizer_state.update_count"}),
        ),
        cohort_activity=activity,
        input_a=next(iter(_decode_tensor_arrays(bundle.input_bytes).values())),
        target_a=next(iter(_decode_tensor_arrays(bundle.target_bytes).values())),
    )


@pytest.mark.parametrize(
    "route",
    (
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="hip"),
        pytest.param(CPU_ROUTE, id="cpu-local-task"),
    ),
)
def test_should_verify_bf16_dot_accumulator_mode_and_fresh_inputs_when_training_runs(
    route: Mapping[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Exported BF16 scenario 2a bundle and two distinct finite input/target batches.
    fx = _load_2a_fixture(tmp_path)
    _assert_bf16_dot_and_f32_accumulator_mode(fx.manifest, fx.block_count)
    input_b = np.flip(fx.input_a, axis=1).copy() * np.float32(-0.75) + np.float32(0.125)
    target_b = np.flip(fx.target_a, axis=1).copy() + np.float32(0.25)
    assert not np.array_equal(input_b, fx.input_a) and not np.array_equal(target_b, fx.target_a)
    # When: Running exported training on input A then distinct input B via staging-buffer readback.
    before_default_runtimes = len(runtime_owner._DEFAULT_RUNTIME)
    with _staging_route_runtime(route, monkeypatch):
        with ExportedResidentSession(
            fx.manifest,
            ExportedSessionInputs(
                fx.parameters,
                fx.input_a,
                fx.target_a,
                optimizer_state_by_name=fx.optimizer_state,
                cohort_activity=fx.cohort_activity,
            ),
        ) as session:
            routes = session.graph_routes()
            captured_a = session.capture_graph_step(fx.input_a, fx.target_a)
            loss_1 = session.step_train(fx.input_a, fx.target_a)
            params_1, state_1 = session.read_parameters(), session.read_state()
            loss_2 = session.step_train(input_b, target_b)
            params_2, state_2 = session.read_parameters(), session.read_state()
        opt_1 = execute_exported_optimizer_step(
            fx.manifest,
            fx.parameters,
            captured_a.parameter_gradients,
            fx.optimizer_state,
            fx.cohort_activity,
        )
        graph_b = execute_exported_graph(fx.manifest, params_1, input_b, target_b)
        opt_2 = execute_exported_optimizer_step(
            fx.manifest, params_1, graph_b.parameter_gradients, state_1, fx.cohort_activity
        )
        graph_repeat_a = execute_exported_graph(fx.manifest, params_1, fx.input_a, fx.target_a)
    # Then: Requested BF16/F32-accum routes match expected device, stay isolated, and read fresh B.
    assert len(runtime_owner._DEFAULT_RUNTIME) == before_default_runtimes
    _assert_route_receipts(route, routes)
    opposite_route = CPU_ROUTE if route is GPU_ROUTE else GPU_ROUTE
    with pytest.raises(AssertionError):
        _assert_route_receipts(opposite_route, routes)
    fwd_records, bwd_records = _pack_graph_records(fx.manifest, captured_a)
    assert_graph_phase_roles(
        judge_scenario_graph_phase(
            fx.phase, "forward", fwd_records, forward_name=scenario_forward_name
        )
    )
    assert_graph_phase_roles(judge_scenario_graph_phase(fx.phase, "backward", bwd_records))
    assert np.isfinite(loss_1) and loss_1 == float(captured_a.loss)
    assert np.isfinite(loss_2) and loss_2 == float(graph_b.loss)
    assert loss_2 != loss_1 and loss_2 != float(graph_repeat_a.loss)
    assert any(
        not np.array_equal(params_1[name], fx.parameters[name])
        for name in fx.manifest.parameter_names
    )
    assert any(
        not np.array_equal(params_2[name], params_1[name]) for name in fx.manifest.parameter_names
    )
    assert any(not np.array_equal(state_2[name], state_1[name]) for name in state_1)
    for name in fx.manifest.parameter_names:
        np.testing.assert_array_equal(params_1[name], opt_1.parameters[name])
        np.testing.assert_array_equal(params_2[name], opt_2.parameters[name])
    for name, expected_tensor in opt_1.state_arrays.items():
        np.testing.assert_array_equal(state_1[name], expected_tensor)
    for name, expected_tensor in opt_2.state_arrays.items():
        np.testing.assert_array_equal(state_2[name], expected_tensor)


def _route_receipt_pair(
    *,
    hal_driver: str,
    compiler_target_device: str,
    rocm_version: str,
    target_architecture: str,
) -> tuple[IreeRouteEvidence, IreeRouteEvidence]:
    def _one(numeric_route: str) -> IreeRouteEvidence:
        return IreeRouteEvidence(
            compiler_version="3.10.0",
            runtime_version="3.10.0",
            rocm_version=rocm_version,
            compiler_target_device=compiler_target_device,
            target_architecture=target_architecture,
            hal_driver=hal_driver,
            hal_device_id="0",
            hal_device_name="device",
            hal_device_path="path",
            hal_devices_enumerated=1,
            stablehlo_module_sha256="a" * 64,
            vmfb_sha256="b" * 64,
            numeric_route=numeric_route,
            reduction_route="fp32_accum",
            contraction_policy="exact",
            nonfinite_status_route="status",
            input_transfer_route="transfer",
            layout_materialization_count=0,
        )

    return (
        _one("jax_exported_stablehlo_bf16_forward"),
        _one("jax_exported_stablehlo_bf16_backward"),
    )


def test_should_reject_swapped_cpu_and_gpu_route_receipts_when_route_proof_checks_device() -> None:
    # Given: Matching HIP and local-task forward/backward route evidence pairs.
    cpu_pair = _route_receipt_pair(
        hal_driver="local-task",
        compiler_target_device="local",
        rocm_version=execution_target.ROCM_NOT_USED,
        target_architecture="host",
    )
    gpu_pair = _route_receipt_pair(
        hal_driver="hip",
        compiler_target_device="hip",
        rocm_version="7.2.0",
        target_architecture="gfx1151",
    )
    mismatched_target_pair = (
        gpu_pair[0],
        replace(gpu_pair[1], compiler_target_device="local"),
    )
    # When: Checking matching, swapped, mixed-phase, and target-mismatched receipts.
    _assert_route_receipts(CPU_ROUTE, cpu_pair)
    _assert_route_receipts(GPU_ROUTE, gpu_pair)
    # Then: Every swapped or partially mismatched forward/backward receipt is rejected.
    with pytest.raises(AssertionError):
        _assert_route_receipts(GPU_ROUTE, cpu_pair)
    with pytest.raises(AssertionError):
        _assert_route_receipts(CPU_ROUTE, gpu_pair)
    with pytest.raises(AssertionError):
        _assert_route_receipts(GPU_ROUTE, (gpu_pair[0], cpu_pair[1]))
    with pytest.raises(AssertionError):
        _assert_route_receipts(CPU_ROUTE, (cpu_pair[0], gpu_pair[1]))
    with pytest.raises(AssertionError):
        _assert_route_receipts(GPU_ROUTE, mismatched_target_pair)


def test_should_leave_default_runtime_empty_when_gpu_and_cpu_route_contexts_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An empty process-global default runtime and unset execution target selection.
    isolated_default: list[runtime_owner._IreeKernelRuntime] = []
    monkeypatch.setattr(runtime_owner, "_DEFAULT_RUNTIME", isolated_default)
    monkeypatch.setattr(execution_target._SELECTION, "current", None)
    observed_gpu: list[tuple[execution_target.IreeExecutionTarget, str]] = []

    class _ScopedGpuOwner:
        def __init__(self) -> None:
            self._target = execution_target.selected_execution_target()
            observed_gpu.append((self._target, "init"))

        @contextmanager
        def activate(self) -> Iterator[None]:
            observed_gpu.append((self._target, "enter"))
            try:
                yield
            finally:
                observed_gpu.append((self._target, "exit"))

        def close(self) -> None:
            observed_gpu.append((self._target, "close"))

    # When: Running GPU_ROUTE, CPU_ROUTE, and then in-process CPU capabilities publication.
    with pytest.MonkeyPatch.context() as gpu_patch:
        gpu_patch.setattr(
            jax_exported_qualification_support, "KernelExecutionOwner", _ScopedGpuOwner
        )
        with iree_route_runtime(GPU_ROUTE):
            assert execution_target.selected_execution_target() is execution_target.HIP_TARGET
    with iree_route_runtime(CPU_ROUTE):
        identity = runtime_owner._query_runtime_identity()
        assert identity.hal_driver == "local-task"
        assert identity.compiler_target_device == "local"
    assert isolated_default == []
    assert execution_target._SELECTION.current is None
    try:
        _run_cpu_cap_test(tmp_path)
    finally:
        for created in isolated_default:
            created.close()
        isolated_default.clear()
    # Then: Both routes used scoped owners and subsequent in-process CPU capabilities succeeded.
    assert observed_gpu == [
        (execution_target.HIP_TARGET, "init"),
        (execution_target.HIP_TARGET, "enter"),
        (execution_target.HIP_TARGET, "exit"),
        (execution_target.HIP_TARGET, "close"),
    ]
