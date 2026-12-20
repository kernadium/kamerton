"""The IREE route targets: the GPU route on the HIP driver, the CPU route on local-task only."""

import importlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_iree._internal.iree_runtime_api import kernel_runtime_api
from kamerton_iree.kernels import execution_target, host_cpu_target
from kamerton_iree.kernels.errors import KernelError, TargetIdentityNotObservedError
from kamerton_iree.kernels.execution_owner import KernelExecutionOwner
from kamerton_iree.kernels.execution_target import (
    HIP_TARGET,
    LOCAL_TASK_TARGET,
    ROCM_NOT_USED,
    IreeExecutionTarget,
    open_target_device,
)
from kamerton_iree.kernels.native_ports import NativeDeviceArray, NativeHalDriver
from kamerton_iree.kernels.runtime_owner import _default_runtime
from kamerton_iree.kernels.storage_port import read_device_array_to_host
from kamerton_iree.runner.ordinary_route import (
    _authenticate_executed_routes,
    route_flushes_subnormals,
)
from runtime.synthetic_runtime_test_support import (
    synthetic_runtime,
    write_synthetic_rocm_version,
)

# The module itself: runtime ownership stays explicit under runtime_owner.
runtime_owner_module = importlib.import_module("kamerton_iree.kernels.runtime_owner")
_HIP_RECORD = {"device_id": 1, "path": "GPU-synthetic", "name": "synthetic GPU"}
_LOCAL_TASK_RECORD = {"device_id": 0, "path": "", "name": "default"}
_ADD_MODULE = """
module @add_probe {
  func.func public @main(%left: tensor<2x3xf32>, %right: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %sum = stablehlo.add %left, %right : tensor<2x3xf32>
    return %sum : tensor<2x3xf32>
  }
}
"""


def _synthetic_runtime(*records: dict[str, object]) -> SimpleNamespace:
    """A synthetic driver/query/factory surface offering these records; it executes nothing."""
    return synthetic_runtime(*records)[0]


def test_should_refuse_a_target_when_no_route_names_it() -> None:
    # Given: a target that is not one of the engine's two route targets.
    foreign = replace(LOCAL_TASK_TARGET, hal_driver="unknown_backend_a")
    # When: it is offered for selection.
    with pytest.raises(ValueError, match="not one of the engine's route choices"):
        execution_target.select_execution_target(foreign)
    # Then: the process keeps the HIP default.
    assert execution_target.selected_execution_target() is HIP_TARGET


def test_should_refuse_another_target_when_the_process_already_selected_one() -> None:
    # Given: a one-request process whose admission selected the CPU route's target.
    execution_target.select_execution_target(LOCAL_TASK_TARGET)
    # When: a second admission offers the GPU route's target.
    with pytest.raises(ValueError, match="already selected another route"):
        execution_target.select_execution_target(HIP_TARGET)
    # Then: the first selection stands; selecting it again changes nothing.
    execution_target.select_execution_target(LOCAL_TASK_TARGET)
    assert execution_target.selected_execution_target() is LOCAL_TASK_TARGET


@pytest.mark.parametrize(
    ("target", "record", "rocm_version"),
    (
        pytest.param(HIP_TARGET, _HIP_RECORD, "synthetic-rocm-0.0.0", id="hip-route"),
        pytest.param(LOCAL_TASK_TARGET, _LOCAL_TASK_RECORD, ROCM_NOT_USED, id="cpu-route"),
    ),
)
def test_should_open_only_its_own_driver_when_its_route_runtime_starts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target: IreeExecutionTarget,
    record: dict[str, object],
    rocm_version: str,
) -> None:
    # Given: a synthetic runtime surface offering one device record and a route-scoped ROCM_PATH.
    if target is HIP_TARGET:
        rocm_root = write_synthetic_rocm_version(tmp_path, rocm_version)
        monkeypatch.setenv("ROCM_PATH", str(rocm_root))
    else:
        monkeypatch.setenv("ROCM_PATH", str(tmp_path / "absent-rocm"))
    runtime: Any = _synthetic_runtime(record)
    # When: the target opens its device.
    opened = open_target_device(runtime, target)
    # Then: only the target's own driver opened, and the identity copies the raw record.
    runtime.get_driver.assert_called_once_with(target.hal_driver)
    identity = opened.selection.identity
    assert (identity.hal_driver, identity.compiler_target_device) == (
        target.hal_driver,
        target.compiler_target_device,
    )
    assert (identity.hal_device_id, identity.hal_device_path, identity.hal_device_name) == (
        str(record["device_id"]),
        record["path"],
        record["name"],
    )
    assert identity.rocm_version == rocm_version


@pytest.mark.parametrize(
    ("target", "record"),
    (
        pytest.param(HIP_TARGET, _HIP_RECORD | {"path": ""}, id="hip-empty-path"),
        pytest.param(LOCAL_TASK_TARGET, _LOCAL_TASK_RECORD | {"path": None}, id="cpu-no-path"),
        pytest.param(LOCAL_TASK_TARGET, _LOCAL_TASK_RECORD | {"name": ""}, id="cpu-no-name"),
    ),
)
def test_should_refuse_the_device_record_when_its_path_or_name_breaks_the_target_rule(
    target: IreeExecutionTarget, record: dict[str, object]
) -> None:
    # Given: a device record whose path or name breaks the target's own rule.
    runtime: Any = _synthetic_runtime(record)
    # When: the target opens its device.
    with pytest.raises(TargetIdentityNotObservedError, match="lacks its exact raw path/name"):
        open_target_device(runtime, target)
    # Then: no device is created from the refused record.
    runtime.get_driver.return_value.create_device.assert_not_called()


@pytest.mark.parametrize(
    "records",
    (
        pytest.param((), id="no-record"),
        pytest.param((_LOCAL_TASK_RECORD, _LOCAL_TASK_RECORD | {"device_id": 1}), id="two-records"),
    ),
)
def test_should_not_observe_the_target_when_its_driver_offers_other_than_one_record(
    records: Sequence[dict[str, object]],
) -> None:
    # Given: the CPU route's driver offering no device record or two of them.
    runtime: Any = _synthetic_runtime(*records)
    # When: the CPU route's target opens its device.
    with pytest.raises(TargetIdentityNotObservedError, match="requires exactly one") as refusal:
        open_target_device(runtime, LOCAL_TASK_TARGET)
    # Then: the refusal keeps its runtime-failure code and no device is created.
    assert isinstance(refusal.value, KernelError)
    runtime.get_driver.return_value.create_device.assert_not_called()


@pytest.mark.parametrize(
    "owner",
    (
        pytest.param(False, id="default-runtime"),
        pytest.param(True, id="execution-owner"),
    ),
)
def test_should_refuse_a_runtime_opened_for_another_route_when_the_cpu_route_is_selected(
    monkeypatch: pytest.MonkeyPatch, owner: bool
) -> None:
    # Given: a runtime opened for the HIP target, then the CPU route selected.
    hip_runtime = SimpleNamespace(target=HIP_TARGET)
    if owner:
        monkeypatch.setattr(
            runtime_owner_module,
            "_LOADED_MODEL_RUNTIME",
            SimpleNamespace(get=lambda: hip_runtime),
        )
    else:
        monkeypatch.setattr(runtime_owner_module, "_DEFAULT_RUNTIME", [hip_runtime])
    execution_target.select_execution_target(LOCAL_TASK_TARGET)
    # When: a kernel borrows the process's runtime.
    with pytest.raises(KernelError, match="belongs to another route's execution target"):
        runtime_owner_module._default_runtime()
    # Then: the CPU route stays selected; nothing ran on the HIP runtime.
    assert execution_target.selected_execution_target() is LOCAL_TASK_TARGET


@pytest.mark.parametrize(
    ("dumps", "message"),
    (
        pytest.param((), "exactly one host CPU target", id="no-target"),
        pytest.param(
            ('cpu = "znver5", cpu_features = "+avx2"', 'cpu = "znver4", cpu_features = "+avx2"'),
            "exactly one host CPU target",
            id="two-targets",
        ),
        pytest.param(('cpu = "host", cpu_features = ""',), "host CPU name", id="unresolved-host"),
        pytest.param(('cpu = "", cpu_features = "+avx2"',), "host CPU name", id="empty-name"),
    ),
)
def test_should_refuse_the_host_cpu_target_when_the_dump_does_not_name_one_cpu(
    monkeypatch: pytest.MonkeyPatch, dumps: tuple[str, ...], message: str
) -> None:
    # Given: a stand-in compiler whose dumped executable configurations hold these attributes.
    compiles: list[list[str]] = []

    def compile_str(_module: str, extra_args: list[str]) -> bytes:
        compiles.append(extra_args)
        prefix = "--iree-hal-dump-executable-configurations-to="
        directory = Path(
            next(item for item in extra_args if item.startswith(prefix))[len(prefix) :]
        )
        for index, text in enumerate(dumps):
            (directory / f"configuration_{index}.mlir").write_text(text, encoding="utf-8")
        return b""

    monkeypatch.setattr(
        host_cpu_target, "compiler_api", lambda: SimpleNamespace(compile_str=compile_str)
    )
    # When: the CPU route resolves its host CPU target.
    with pytest.raises(RuntimeError, match=message):
        host_cpu_target.resolved_host_cpu_target()
    # Then: the one probe compiled with the CPU route's own arguments, and no CPU name or
    # feature set was invented from the refused dump.
    assert [arguments[:-1] for arguments in compiles] == [
        list(LOCAL_TASK_TARGET.compiler_arguments)
    ]


def test_should_compile_run_and_authenticate_a_residual_when_only_local_task_is_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the CPU route selected, and every driver the real runtime opens recorded.
    monkeypatch.setattr(execution_target._SELECTION, "current", LOCAL_TASK_TARGET)
    runtime = kernel_runtime_api()
    opened: list[str] = []
    original = runtime.get_driver

    def recorded_driver(name: str) -> NativeHalDriver:
        opened.append(name)
        return original(name)

    monkeypatch.setattr(runtime, "get_driver", recorded_driver)
    left = np.arange(6, dtype=np.float32).reshape(2, 3).copy()
    right = np.full((2, 3), 0.5, dtype=np.float32)
    owner = KernelExecutionOwner()
    try:
        # When: one exported module compiles for the host CPU and runs on the local-task device.
        with owner.activate():
            rt = _default_runtime()
            loaded = rt.loaded_exported("add_probe", _ADD_MODULE)
            device_output = cast(NativeDeviceArray, loaded.live_function()(left, right))
            output = read_device_array_to_host(device_output)
            route = rt.route(
                loaded,
                numeric_route="exported_stablehlo_add_fp32",
                nonfinite_status_route="host_check",
            )
    finally:
        owner.close()
    # Then: only local-task opened, the sum is exact and the route passes authentication.
    assert opened == ["local-task"]
    np.testing.assert_array_equal(output, left + right)
    assert (route.hal_driver, route.compiler_target_device, route.target_architecture) == (
        "local-task",
        "local",
        "host",
    )
    assert (route.hal_device_id, route.hal_device_path, route.rocm_version) == (
        "0",
        "",
        ROCM_NOT_USED,
    )
    assert route.input_transfer_route == "iree_runtime_numpy_to_local_task"
    assert route.contraction_policy == f"forbid+{LOCAL_TASK_TARGET.contraction_declaration}"
    _authenticate_executed_routes((route,))


def test_should_declare_subnormal_flushing_when_iree_route_target_and_mode_are_inspected() -> None:
    # Given: IREE HIP GPU and local-task CPU route configurations across FP32 and BF16 modes.
    def _route(
        backend: str, provider: str, target: str, device: str, dtype: str
    ) -> RequestedExecution:
        return RequestedExecution(
            engine_id="python_iree",
            backend_id=backend,
            provider_id=provider,
            configuration_id="python_iree_test",
            target_id=target,
            device_id=device,
            compute_dtype=dtype,
            accumulation_dtype="fp32",
            storage_dtype=dtype,
            master_dtype="fp32",
            materialization_permission="none",
        )

    hip_fp32 = _route("rocm_hip", "iree_hip", "gpu", "hip_gpu0", "fp32")
    hip_bf16 = _route("rocm_hip", "iree_hip", "gpu", "hip_gpu0", "bf16")
    cpu_fp32 = _route("llvm_cpu", "iree_local_task", "cpu", "cpu", "fp32")
    cpu_bf16 = _route("llvm_cpu", "iree_local_task", "cpu", "cpu", "bf16")
    # When: each admitted IREE route reports graph and FP32-optimizer subnormal-flush rules.
    graph_observed = (
        route_flushes_subnormals(hip_fp32),
        route_flushes_subnormals(hip_bf16),
        route_flushes_subnormals(cpu_fp32),
        route_flushes_subnormals(cpu_bf16),
    )
    optimizer_observed = tuple(
        route_flushes_subnormals(route, dtype=route.master_dtype)
        for route in (hip_fp32, hip_bf16, cpu_fp32, cpu_bf16)
    )
    # Then: HIP FP32 and HIP optimizer master/moment judging stay IEEE non-flushing even in BF16
    # mode, whereas HIP BF16 graph roles and all local-task CPU roles declare subnormal flushing.
    assert graph_observed == (False, True, True, True)
    assert optimizer_observed == (False, False, True, True)
