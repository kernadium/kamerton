"""The IREE compile target and HAL driver an ordinary process executes on, chosen by its route.

An ordinary IREE process serves one request. Admitting that request's route selects the route's
execution target before any HAL driver is opened, and the runtime owner compiles for that target,
opens only that target's driver and records its identity. The GPU route compiles for HIP and opens
the HIP driver; the CPU route compiles for the executing machine's own CPU (the local target
device's llvm-cpu backend with target-cpu=host and --iree-opt-data-tiling) and opens the local-task
driver, never the HIP
driver and never the ROCm deployment. Nothing falls back to another target. Library use selects
the same way: the engine's first operation on a configuration selects the route it names, and a
configuration naming no IREE route is refused. Until a route is selected the HIP target is the
default, so every caller that selects nothing keeps the existing HIP-only behaviour, records and
messages unchanged.

Each target is the one owner of its route's facts: route identity, compile arguments, HAL
driver, PROTOCOL-001 target-identity scheme and device-record rule.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version

from kamerton_python_shared.route_selection import (
    OneRequestRouteSelection,
    RouteIdentity,
)

from .errors import KernelError, KernelErrorCode, TargetIdentityNotObservedError
from .native_ports import NativeHalDevice, NativeRuntimeConfig, NativeRuntimeModule
from .runtime_identity import (
    _LLVM_CPU_COMPILER_ARGUMENTS,
    _IreeRuntimeIdentity,
    _IreeRuntimeSelection,
    _runtime_selection,
    _selected_rocm_version,
    hip_compiler_arguments,
    hip_target_architecture,
)

ENGINE_ID = "python_iree"
# The CPU route uses no ROCm deployment, so it records this exact marker where the HIP route
# records the deployment version; authentication requires exactly this marker on that route.
ROCM_NOT_USED = "not_used_by_local_task_route"


@dataclass(frozen=True, slots=True)
class IreeExecutionTarget:
    """One IREE route's target: its identity, compile target, HAL driver and recorded words."""

    # Route identity fields of the route that executes on this target.
    backend_id: str
    provider_id: str
    target_id: str
    device_id: str
    # IREE HAL driver the runtime owner opens; the only driver that route ever opens.
    hal_driver: str
    # Compile target device recorded with every executed route.
    compiler_target_device: str
    # Reads the instruction-set target recorded with every executed route, and the compiler
    # arguments for it. The HIP route detects them when it first compiles (runtime_identity).
    target_architecture_source: Callable[[], str]
    compiler_arguments_source: Callable[[], tuple[str, ...]]
    # PROTOCOL-001 scheme of the target identity this route publishes.
    target_identity_scheme: str
    # Source-local HAL device id the private route's single device record carries.
    hal_device_id: str
    # Device word in input-transfer route names, as in "..._to_hip_...".
    transfer_device: str
    # Device words in refusals, as in "IREE HIP device creation failed".
    device_word: str
    # Whether the driver's device record names a nonempty path; local-task's path is "".
    device_path_required: bool
    # Reads the selected ROCm deployment version (RuntimeError when absent), or ROCM_NOT_USED.
    rocm_version: Callable[[], str]
    # The contraction every executed route of this target declares after the operation's own
    # policy, or None to keep each operation's policy alone. NUMERICS-001 bans no fused or
    # reassociated mechanism; the executed contraction is reported and judged under TOL-001.
    contraction_declaration: str | None
    # Compute dtypes for which this target declares subnormal flush-to-zero behavior.
    flushes_subnormal_dtypes: frozenset[str] = frozenset()

    @property
    def target_architecture(self) -> str:
        """The instruction-set target this route compiles for and records."""
        return self.target_architecture_source()

    @property
    def compiler_arguments(self) -> tuple[str, ...]:
        """The compiler arguments of this route's executables."""
        return self.compiler_arguments_source()

    @property
    def route_identity(self) -> RouteIdentity:
        """The route identity (engine, backend, provider, target, device) of this target."""
        return (ENGINE_ID, self.backend_id, self.provider_id, self.target_id, self.device_id)

    @property
    def provider_route_id(self) -> str:
        """The capability provider route, as in python_iree.rocm_hip.iree_hip."""
        return f"{ENGINE_ID}.{self.backend_id}.{self.provider_id}"

    @property
    def query_source(self) -> str:
        """The runtime query whose record this target's identity copies."""
        return f'iree.runtime.get_driver("{self.hal_driver}").query_available_devices()'

    def admits_record_field(self, name: str, value: object) -> bool:
        """A raw record field is a nonempty string, except the path this driver leaves empty."""
        return type(value) is str and (
            bool(value) or (name in ("hal_device_path", "path") and not self.device_path_required)
        )


HIP_TARGET = IreeExecutionTarget(
    backend_id="rocm_hip",
    provider_id="iree_hip",
    target_id="gpu",
    device_id="hip_gpu0",
    hal_driver="hip",
    compiler_target_device="hip",
    target_architecture_source=hip_target_architecture,
    compiler_arguments_source=hip_compiler_arguments,
    target_identity_scheme="iree_hal_device_tuple",
    hal_device_id="1",
    transfer_device="hip",
    device_word="HIP",
    device_path_required=True,
    rocm_version=_selected_rocm_version,
    contraction_declaration=None,
    # Measured on gfx1151: tests/runtime/test_subnormal_routes.py
    # (test_should_observe_rocm_hip_bf16_flush_and_fp32_preservation_when_stablehlo_executes)
    # observes BF16 subnormal flush to +0 (0x0000 / 0x00000000) while preserving min normal
    # (0x0080) and preserving FP32 subnormals bit-exact (0x00000001, 0x80000001, 0x00400000).
    # Declared route mapping checked in tests/runtime/test_execution_target.py.
    flushes_subnormal_dtypes=frozenset({"bf16"}),
)
# The executing machine's own CPU (llvm-cpu, target-cpu=host, --iree-opt-data-tiling) with IREE's
# CPU microkernels and default floating-point contraction, as an IREE engineer would build it.
LOCAL_TASK_TARGET = IreeExecutionTarget(
    backend_id="llvm_cpu",
    provider_id="iree_local_task",
    target_id="cpu",
    device_id="cpu",
    hal_driver="local-task",
    compiler_target_device="local",
    target_architecture_source=lambda: "host",
    compiler_arguments_source=lambda: _LLVM_CPU_COMPILER_ARGUMENTS,
    target_identity_scheme="iree_local_task_device_tuple",
    hal_device_id="0",
    transfer_device="local_task",
    device_word="local-task CPU",
    device_path_required=False,
    rocm_version=lambda: ROCM_NOT_USED,
    contraction_declaration="iree_llvm_cpu_host_default_fp_contraction_permitted_within_dispatch",
    # Measured on host llvm-cpu: tests/runtime/test_subnormal_routes.py
    # (test_should_observe_llvm_cpu_fp32_subnormal_flush_when_stablehlo_executes and
    # test_should_observe_llvm_cpu_bf16_subnormal_flush_when_stablehlo_executes) observes
    # flush to zero on both FP32 and BF16 dispatches while preserving min normal times one.
    # Declared route mapping checked in tests/runtime/test_execution_target.py.
    flushes_subnormal_dtypes=frozenset({"fp32", "bf16"}),
)
# The engine's route targets, GPU route first; one shared model code runs on every one of them.
ROUTE_TARGETS = (HIP_TARGET, LOCAL_TASK_TARGET)
_SELECTION = OneRequestRouteSelection(
    "IREE execution target", {target.route_identity: target for target in ROUTE_TARGETS}, HIP_TARGET
)


def select_execution_target(target: IreeExecutionTarget) -> None:
    """Select the admitted route's target before this process opens any HAL driver.

    The process serves one request, so it selects one target: selecting the same target again
    changes nothing, and a different second selection is refused.
    """
    _SELECTION.select(target)


def selected_execution_target() -> IreeExecutionTarget:
    """Return the target every compiled module and opened device of this process uses."""
    return _SELECTION.selected()


def route_target(provider_route_id: str) -> IreeExecutionTarget:
    """The target of one capability provider route; another route is refused."""
    for target in ROUTE_TARGETS:
        if target.provider_route_id == provider_route_id:
            return target
    raise ValueError("capability provider route is not one of the engine's route targets")


def driver_target(hal_driver: object) -> IreeExecutionTarget | None:
    """The route target that opens this HAL driver, or None for a foreign driver."""
    return next((target for target in ROUTE_TARGETS if target.hal_driver == hal_driver), None)


def device_transfer_route(template: str) -> str:
    """Name an input-transfer route for the selected target's device ("{device}" in template)."""
    return template.format(device=selected_execution_target().transfer_device)


@dataclass(frozen=True, slots=True)
class OpenedTargetDevice:
    """The one HAL device opened for the target, with its identity and raw query record."""

    config: NativeRuntimeConfig
    selection: _IreeRuntimeSelection

    @property
    def device(self) -> NativeHalDevice:
        return self.config.device


def open_target_device(
    runtime: NativeRuntimeModule, target: IreeExecutionTarget
) -> OpenedTargetDevice:
    """Open the target's sole device record on its own driver and observe its identity."""
    word = target.device_word
    try:
        driver = runtime.get_driver(target.hal_driver)
        devices = driver.query_available_devices()
    except Exception as error:
        raise KernelError(
            KernelErrorCode.RUNTIME_FAILURE,
            f"IREE {word} device enumeration failed: {type(error).__name__}: {error}",
        ) from error
    if len(devices) != 1:
        raise TargetIdentityNotObservedError(
            f"unregistered candidate requires exactly one {word} device, found {len(devices)}"
        )
    record = dict(devices[0])
    if not all(target.admits_record_field(name, record.get(name)) for name in ("name", "path")):
        raise TargetIdentityNotObservedError(
            f"IREE {word} selected device record lacks its exact raw path/name identity"
        )
    try:
        device = driver.create_device(record["device_id"])
        config = runtime.Config(device=device)
    except Exception as error:
        raise KernelError(
            KernelErrorCode.RUNTIME_FAILURE,
            f"IREE {word} device creation failed: {type(error).__name__}: {error}",
        ) from error
    return OpenedTargetDevice(config, _observed_selection(target, record, len(devices)))


def _recorded_rocm_version(target: IreeExecutionTarget) -> str:
    try:
        return target.rocm_version()
    except RuntimeError as error:
        raise KernelError(KernelErrorCode.RUNTIME_FAILURE, str(error)) from error


def _observed_selection(
    target: IreeExecutionTarget, record: Mapping[str, object], enumerated: int
) -> _IreeRuntimeSelection:
    try:
        identity = _IreeRuntimeIdentity(
            compiler_version=version("iree-base-compiler"),
            runtime_version=version("iree-base-runtime"),
            rocm_version=_recorded_rocm_version(target),
            compiler_target_device=target.compiler_target_device,
            target_architecture=target.target_architecture,
            hal_driver=target.hal_driver,
            hal_device_id=str(record["device_id"]),
            hal_device_name=str(record["name"]),
            hal_device_path=str(record["path"]),
            hal_devices_enumerated=enumerated,
        )
        selection = _runtime_selection(identity, record)
    except Exception as error:
        raise KernelError(
            KernelErrorCode.RUNTIME_FAILURE,
            f"IREE {target.device_word} runtime identity query failed: "
            f"{type(error).__name__}: {error}",
        ) from error
    if not identity.hal_device_id:
        raise KernelError(
            KernelErrorCode.RUNTIME_FAILURE,
            f"IREE {target.device_word} runtime returned an empty source-local device identity",
        )
    return selection


__all__ = [
    "ENGINE_ID",
    "HIP_TARGET",
    "LOCAL_TASK_TARGET",
    "ROCM_NOT_USED",
    "ROUTE_TARGETS",
    "IreeExecutionTarget",
    "OpenedTargetDevice",
    "device_transfer_route",
    "driver_target",
    "open_target_device",
    "route_target",
    "select_execution_target",
    "selected_execution_target",
]
