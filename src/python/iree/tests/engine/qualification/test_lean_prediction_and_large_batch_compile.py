"""CPU-only regression tests for lean IREE prediction, weight checks, and B16384 gfx1151 AOT."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_canonical.tensorpack import TensorDType
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    FORWARD_CONTROL_SCHEMA,
)
from numpy.typing import NDArray
from runner.test_runner_cli import _protocol_request, _tensorpack_bytes, _write_file

from engine.qualification.jax_exported_qualification_support import (
    CPU_ROUTE,
    compile_scenario_for_hip_gfx1151_aot,
    iree_route_runtime,
)
from kamerton_iree.engine.errors import EngineError, EngineErrorCode
from kamerton_iree.engine.jax_exported import (
    ExportedResidentSession,
    ExportedSessionInputs,
    export_configuration_stablehlo_bundle,
    load_exported_manifest,
)
from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.route_evidence import IreeRouteEvidence
from kamerton_iree.kernels.storage_port import read_device_array_to_host
from kamerton_iree.runner import ordinary_graph
from kamerton_iree.runner.ordinary_admission import (
    admit_configuration,
    array_to_record,
    encode_records,
    parameter_budget,
)
from kamerton_iree.runner.ordinary_route import (
    _authenticate_executed_routes,
    private_route_expectation,
)

SOURCE_ROOT = Path(__file__).resolve().parents[6]
_REDUCE_2D_PATTERN = re.compile(r"across dimensions = \[0, 1\]")


def _forward_only_config(
    *,
    compute_dtype: Literal["bf16", "fp32"],
    output_bias: bool = False,
    batch_size: int = 2,
) -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        execution_configuration=ExecutionConfiguration(
            engine_id="python_iree",
            backend_id="llvm_cpu",
            provider_id="iree_local_task",
            configuration_id="python_iree_test",
            target_id="cpu",
            device_id="cpu",
            master_dtype="fp32",
            compute_dtype=compute_dtype,
            accumulation_dtype="fp32",
            storage_dtype=compute_dtype,
            materialization_permission="none",
        ),
        model_configuration=ModelConfiguration(
            input_width=4,
            model_width=6,
            intermediate_width=8,
            block_count=2,
            output_width=3,
            output_bias=output_bias,
            rms_epsilon=1.0e-5,
        ),
        optimizer_configuration=None,
        workload_configuration=WorkloadConfiguration(batch_size=batch_size, loss_identity=None),
    )


def _sample_parameters(
    configuration: ConfigurationRecord, seed: int = 20261203
) -> dict[str, NDArray[Any]]:
    rng = np.random.default_rng(seed)
    return {
        item.name.canonical_name: rng.normal(0.0, 0.25, size=tuple(item.shape.dimensions)).astype(
            np.float32
        )
        for item in plan_parameter_shapes(configuration.model_configuration)
    }


@pytest.mark.parametrize(
    ("compute_dtype", "output_bias"),
    (("bf16", False), ("bf16", True), ("fp32", False)),
    ids=("bf16-no-bias", "bf16-bias", "fp32-no-bias"),
)
def test_should_match_full_forward_bit_for_bit_when_lean_prediction_session_runs(
    tmp_path: Path,
    compute_dtype: Literal["bf16", "fp32"],
    output_bias: bool,
) -> None:
    # Given: full and lean prediction bundles exported for the same forward-only configuration.
    configuration = _forward_only_config(compute_dtype=compute_dtype, output_bias=output_bias)
    config_bytes = serialize_configuration(configuration)
    full_manifest = export_configuration_stablehlo_bundle(
        SOURCE_ROOT, config_bytes, tmp_path / "full", include_optimizer=False, prediction_only=False
    )
    lean_manifest = export_configuration_stablehlo_bundle(
        SOURCE_ROOT, config_bytes, tmp_path / "lean", include_optimizer=False, prediction_only=True
    )
    params = _sample_parameters(configuration)
    rng = np.random.default_rng(7)
    batch_zero = rng.normal(0.0, 0.5, size=(2, 4)).astype(np.float32)
    batch_one = rng.normal(0.0, 0.5, size=(2, 4)).astype(np.float32)

    # When: running full capture_forward and lean step_forward / step_forward_device on CPU.
    with iree_route_runtime(CPU_ROUTE):
        with ExportedResidentSession(
            full_manifest, ExportedSessionInputs(params, batch_zero)
        ) as full_session:
            full_zero = full_session.capture_forward(batch_zero)
            full_one = full_session.capture_forward(batch_one)
        with ExportedResidentSession(
            lean_manifest, ExportedSessionInputs(params, batch_zero)
        ) as lean_session:
            dev_one = lean_session.upload_input(batch_one)
            lean_zero_dev, _route_zero = lean_session.step_forward(batch_zero)
            lean_one_dev, _route_one = lean_session.step_forward_device(dev_one)
            lean_zero = read_device_array_to_host(lean_zero_dev)
            lean_one = read_device_array_to_host(lean_one_dev)
            with pytest.raises(ValueError, match="does not retain fp32 master parameters"):
                lean_session.read_parameters()

    # Then: lean manifest emits 2 outputs with prepared_parameters=True and matches bit-for-bit.
    assert lean_manifest.prepared_parameters is True
    assert full_manifest.prepared_parameters is False
    assert lean_manifest.forward.output_names == ("activation_cache.output_projection", "finite")
    assert len(full_manifest.forward.output_names) > 2
    assert (
        lean_zero.tobytes()
        == full_zero.forward_arrays["activation_cache.output_projection"].tobytes()
    )
    assert (
        lean_one.tobytes()
        == full_one.forward_arrays["activation_cache.output_projection"].tobytes()
    )


@pytest.mark.parametrize(
    ("compute_dtype", "bad_value"),
    (
        ("bf16", float("nan")),
        ("bf16", float("inf")),
        ("bf16", float("-inf")),
        ("bf16", 3.4028235e38),
        ("fp32", float("nan")),
        ("fp32", float("inf")),
    ),
    ids=("bf16-nan", "bf16-pos-inf", "bf16-neg-inf", "bf16-overflow", "fp32-nan", "fp32-inf"),
)
def test_should_refuse_nonfinite_or_bf16_overflow_weights_when_lean_session_loads(
    tmp_path: Path,
    compute_dtype: Literal["bf16", "fp32"],
    bad_value: float,
) -> None:
    # Given: a valid lean prediction bundle and parameters containing one nonfinite/overflow weight.
    configuration = _forward_only_config(compute_dtype=compute_dtype)
    manifest = export_configuration_stablehlo_bundle(
        SOURCE_ROOT,
        serialize_configuration(configuration),
        tmp_path / compute_dtype,
        include_optimizer=False,
        prediction_only=True,
    )
    params = _sample_parameters(configuration)
    first_name = manifest.parameter_names[0]
    bad_params = {name: array.copy() for name, array in params.items()}
    bad_params[first_name].flat[0] = np.float32(bad_value)
    valid_input = np.zeros((2, 4), dtype=np.float32)
    bad_input = np.full((2, 4), np.float32("nan"), dtype=np.float32)

    # When: opening a session with the corrupted weight or stepping a valid session with NaN input.
    with iree_route_runtime(CPU_ROUTE):
        with pytest.raises(EngineError) as load_refusal:
            ExportedResidentSession(manifest, ExportedSessionInputs(bad_params, valid_input))
        with (
            ExportedResidentSession(
                manifest, ExportedSessionInputs(params, valid_input)
            ) as session,
            pytest.raises(EngineError) as step_refusal,
        ):
            session.step_forward(bad_input)

    # Then: invalid weight load and invalid input step both fail closed with NONFINITE.
    assert load_refusal.value.code is EngineErrorCode.NONFINITE
    assert step_refusal.value.code is EngineErrorCode.NONFINITE


def test_should_refuse_malformed_prepared_parameters_when_manifest_or_bridge_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a valid lean bundle copied into variants with corrupted prepared_parameters metadata.
    configuration = _forward_only_config(compute_dtype="bf16")
    config_bytes = serialize_configuration(configuration)
    base_dir = tmp_path / "base"
    export_configuration_stablehlo_bundle(
        SOURCE_ROOT, config_bytes, base_dir, include_optimizer=False, prediction_only=True
    )
    base_doc = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))

    def write_variant(name: str, mutate: dict[str, object]) -> Path:
        variant_dir = tmp_path / name
        variant_dir.mkdir()
        for entry in base_dir.iterdir():
            if entry.name != "manifest.json":
                (variant_dir / entry.name).write_bytes(entry.read_bytes())
        doc = json.loads(json.dumps(base_doc))
        doc.update(mutate)
        (variant_dir / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        return variant_dir

    bad_type_dir = write_variant("bad_type", {"prepared_parameters": "yes"})
    extra_leaf_fwd = dict(base_doc["forward"])
    extra_leaf_fwd["output_names"] = [*extra_leaf_fwd["output_names"], "activation_cache.input"]
    extra_leaf_dir = write_variant(
        "extra_leaf",
        {
            "forward_leaf_names": ["activation_cache.output_projection", "activation_cache.input"],
            "forward_leaf_dtypes": ["bf16", "bf16"],
            "forward": extra_leaf_fwd,
        },
    )

    # When: loading malformed manifests or requesting prediction_only with include_optimizer=True.
    # Then: every invalid combination fails closed with ValueError.
    with pytest.raises(ValueError, match="field 'prepared_parameters' must be a boolean"):
        load_exported_manifest(bad_type_dir)
    with pytest.raises(ValueError, match="prepared_parameters manifest requires forward-only"):
        load_exported_manifest(extra_leaf_dir)
    with pytest.raises(ValueError, match="requires include_optimizer=False"):
        export_configuration_stablehlo_bundle(
            SOURCE_ROOT,
            config_bytes,
            tmp_path / "bad_flag",
            include_optimizer=True,
            prediction_only=True,
        )


def test_should_authenticate_routes_once_when_forward_sequence_executes_multiple_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a 4-step forward_sequence request on CPU_ROUTE with route-auth call counter.
    configuration = _forward_only_config(compute_dtype="bf16", batch_size=2)
    params = _sample_parameters(configuration)
    work_dir = tmp_path / "fwd_seq"
    work_dir.mkdir()
    param_records = tuple(
        array_to_record(name, params[name], TensorDType.FP32) for name in sorted(params)
    )
    params_meta = _write_file(
        work_dir, "params.tpk", encode_records(param_records, parameter_budget(configuration))
    )
    batch_zero = _write_file(
        work_dir,
        "in0.tpk",
        _tensorpack_bytes("input", np.full((2, 4), 0.25, dtype=np.float32), TensorDType.FP32),
    )
    batch_one = _write_file(
        work_dir,
        "in1.tpk",
        _tensorpack_bytes("input", np.full((2, 4), -0.5, dtype=np.float32), TensorDType.FP32),
    )
    control = _write_file(
        work_dir,
        f"{FORWARD_CONTROL_ROLE}.json",
        rfc8785.dumps({"schema": FORWARD_CONTROL_SCHEMA, "forward_count": 4}),
    )
    tpk = {
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
    }
    config_doc = json.loads(serialize_configuration(configuration).decode("utf-8"))
    request_bytes = _protocol_request(
        "fwd-hoist-001",
        "forward",
        configuration=config_doc,
        inputs=[
            {"name": "parameters", **tpk, **params_meta},
            {
                "name": FORWARD_CONTROL_ROLE,
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                **control,
            },
            {"name": "step_00000000_input", **tpk, **batch_zero},
            {"name": "step_00000001_input", **tpk, **batch_one},
        ],
        expected_outputs=[{"name": "output", "path": "outputs/output.tpk", **tpk}],
    )
    auth_calls = 0

    def counted_auth(routes: tuple[IreeRouteEvidence, ...]) -> None:
        nonlocal auth_calls
        auth_calls += 1
        _authenticate_executed_routes(routes)

    monkeypatch.setattr(execution_target._SELECTION, "current", None)
    monkeypatch.setattr(ordinary_graph, "_authenticate_executed_routes", counted_auth)

    # When: preparing and executing all 4 steps over one PreparedExportedForwardSequence.
    admitted = admit_configuration(
        request_bytes,
        "forward",
        private_route_expectation(parse_request(request_bytes)),
    )
    prepared = ordinary_graph.prepare_forward_sequence(admitted, work_dir)
    with ordinary_graph.PreparedExportedForwardSequence(prepared) as sequence:
        sequence.run(sequence.work_limit)
        payloads = ordinary_graph.capture_forward_sequence_payloads(prepared, sequence.finish())

    # Then: route authentication ran once at preparation (not 4 times) and output payload published.
    assert auth_calls == 1
    assert len(payloads["output"]) > 0


def test_should_compile_network_2_batch_16384_without_lds_overflow_when_targeting_gfx1151(
    tmp_path: Path,
) -> None:
    # Given: Network-2 batch-16,384 BF16 forward-only configuration exported for lean prediction.
    profile = json.loads(
        (SOURCE_ROOT / "benchmarks/profiles/network-2-batch16384.json").read_text(encoding="utf-8")
    )
    configuration = ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        execution_configuration=ExecutionConfiguration(
            engine_id="python_iree",
            backend_id="rocm_hip",
            provider_id="iree_hip",
            configuration_id="python_iree_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp32",
            storage_dtype="bf16",
            materialization_permission="none",
        ),
        model_configuration=ModelConfiguration(**profile["model_configuration"]),
        optimizer_configuration=None,
        workload_configuration=WorkloadConfiguration(batch_size=16384, loss_identity=None),
    )
    manifest = export_configuration_stablehlo_bundle(
        SOURCE_ROOT,
        serialize_configuration(configuration),
        tmp_path / "n2_b16384_pred",
        include_optimizer=False,
        prediction_only=True,
    )

    # When: AOT-compiling graph_forward for AMD gfx1151 on CPU (no GPU execution).
    compiled = compile_scenario_for_hip_gfx1151_aot(manifest)

    # Then: compilation succeeds with 0 shared-memory errors, 2 outputs, and no 2D [0, 1] reduces.
    assert manifest.prepared_parameters is True
    assert manifest.forward.output_names == ("activation_cache.output_projection", "finite")
    assert _REDUCE_2D_PATTERN.search(manifest.forward.mlir_text) is None
    assert set(compiled) == {"graph_forward"}
    assert len(compiled["graph_forward"]) > 0
