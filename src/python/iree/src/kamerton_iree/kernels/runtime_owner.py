"""Process-local IREE runtime owner and exported StableHLO compilation entry."""

from __future__ import annotations

import atexit
import hashlib
import threading
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field

from .._internal.iree_compiler_api import compiler_api
from .._internal.iree_runtime_api import kernel_runtime_api
from ..kernels.native_ports import (
    NativeHalDevice,
    NativeRuntimeConfig,
    NativeSystemContext,
    NativeVmFunction,
)
from ..kernels.route_evidence import IreeRouteEvidence
from ..kernels.runtime_identity import (
    _IreeRuntimeIdentity,
    _IreeRuntimeSelection,
)
from .errors import KernelError, KernelErrorCode
from .execution_target import (
    IreeExecutionTarget,
    device_transfer_route,
    open_target_device,
    selected_execution_target,
)

__all__ = [
    "IreeRouteEvidence",
    "KernelError",
    "KernelErrorCode",
    "_IreeRuntimeIdentity",
    "compile_exported_stablehlo",
]


@dataclass(frozen=True)
class _LoadedKernel:
    context: NativeSystemContext | None = field(repr=False)
    function: NativeVmFunction | None = field(repr=False)
    stablehlo_sha256: str
    vmfb_sha256: str
    vmfb_bytes: bytes = field(repr=False)

    def _release_function(self) -> None:
        object.__setattr__(self, "function", None)

    def _release_context(self) -> None:
        object.__setattr__(self, "context", None)

    def live_function(self) -> NativeVmFunction:
        """Borrow only a live vendor callable; released owners are never dispatched."""
        if self.function is None:
            raise RuntimeError("IREE loaded function is closed")
        return self.function


class _IreeKernelRuntime:
    def __init__(self) -> None:
        # Authenticate borrowed APIs only when an execution owner is created.
        # Importing structural kernel ports must not request the SDK or a device.
        self._compiler = compiler_api()
        self._runtime = kernel_runtime_api()
        # The admitted route's target: its compile arguments and its own HAL driver only.
        self.target: IreeExecutionTarget = selected_execution_target()
        opened = open_target_device(self._runtime, self.target)
        self._config: NativeRuntimeConfig | None = opened.config
        self._identity = opened.selection.identity
        self._selection = opened.selection
        self._exported_modules: dict[tuple[str, str, tuple[str, ...], str], _LoadedKernel] = {}
        self._lock = threading.Lock()
        self._closed = False

    def _closed_message(self) -> str:
        return f"IREE {self.target.device_word} runtime is closed"

    def close(self) -> None:
        """Release every owned native object in dependency order exactly once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loaded_kernels = tuple(self._exported_modules.values())
            self._exported_modules.clear()
            for loaded in loaded_kernels:
                loaded._release_function()
            for loaded in loaded_kernels:
                loaded._release_context()
            self._config = None

    def selection(self) -> _IreeRuntimeSelection:
        """Borrow the retained raw query record; no second enumeration or device."""
        with self._lock:
            if self._closed:
                raise KernelError(KernelErrorCode.RUNTIME_FAILURE, self._closed_message())
            return self._selection

    def identity(self) -> _IreeRuntimeIdentity:
        """Return the immutable identity of the live process-local device context."""
        with self._lock:
            if self._closed:
                raise KernelError(KernelErrorCode.RUNTIME_FAILURE, self._closed_message())
            return self._identity

    def borrow_device(self) -> NativeHalDevice:
        """Borrow the selected live HAL device for an engine-private adapter."""
        with self._lock:
            if self._closed or self._config is None:
                raise KernelError(KernelErrorCode.RUNTIME_FAILURE, self._closed_message())
            return self._config.device

    def loaded_exported(
        self,
        module_name: str,
        module_text: str,
        *,
        entry_name: str = "main",
        extra_compiler_arguments: tuple[str, ...] = (),
    ) -> _LoadedKernel:
        """Compile and cache an externally exported named StableHLO module on this runtime."""
        key = (module_name, entry_name, extra_compiler_arguments, module_text)
        with self._lock:
            if self._closed:
                raise KernelError(KernelErrorCode.RUNTIME_FAILURE, self._closed_message())
            if key in self._exported_modules:
                return self._exported_modules[key]
            stablehlo_sha256 = hashlib.sha256(module_text.encode()).hexdigest()
            try:
                args = [*self.target.compiler_arguments, *extra_compiler_arguments]
                vmfb = self._compiler.compile_str(module_text, extra_args=args)
                context = self._runtime.SystemContext(config=self._config)
                context.add_vm_module(self._runtime.VmModule.copy_buffer(context.instance, vmfb))
                bound_module = getattr(context.modules, module_name)
                function = getattr(bound_module, entry_name)
            except Exception as error:
                raise KernelError(
                    KernelErrorCode.RUNTIME_FAILURE,
                    f"IREE exported {module_name}.{entry_name} failed: "
                    f"{type(error).__name__}: {error}",
                ) from error
            loaded = _LoadedKernel(
                context, function, stablehlo_sha256, hashlib.sha256(vmfb).hexdigest(), vmfb
            )
            self._exported_modules[key] = loaded
            return loaded

    def route(
        self,
        loaded: _LoadedKernel,
        numeric_route: str,
        nonfinite_status_route: str,
        reduction_route: str = "no_numeric_reduction",
        contraction_policy: str = "forbid",
    ) -> IreeRouteEvidence:
        identity = self.identity()
        return IreeRouteEvidence(
            compiler_version=identity.compiler_version,
            runtime_version=identity.runtime_version,
            rocm_version=identity.rocm_version,
            compiler_target_device=identity.compiler_target_device,
            target_architecture=identity.target_architecture,
            hal_driver=identity.hal_driver,
            hal_device_id=identity.hal_device_id,
            hal_device_name=identity.hal_device_name,
            hal_device_path=identity.hal_device_path,
            hal_devices_enumerated=identity.hal_devices_enumerated,
            stablehlo_module_sha256=loaded.stablehlo_sha256,
            vmfb_sha256=loaded.vmfb_sha256,
            numeric_route=numeric_route,
            reduction_route=reduction_route,
            # The operation's own declared policy, then the CPU route's executed contraction.
            contraction_policy=(
                contraction_policy
                if self.target.contraction_declaration is None
                else f"{contraction_policy}+{self.target.contraction_declaration}"
            ),
            nonfinite_status_route=nonfinite_status_route,
            input_transfer_route=device_transfer_route("iree_runtime_numpy_to_{device}"),
            layout_materialization_count=0,
        )


_DEFAULT_RUNTIME: list[_IreeKernelRuntime] = []
_DEFAULT_RUNTIME_LOCK = threading.Lock()
_DEFAULT_RUNTIME_CLOSED = threading.Event()
_LOADED_MODEL_RUNTIME: ContextVar[_IreeKernelRuntime | None] = ContextVar(
    "iree_loaded_model_runtime", default=None
)


def _default_runtime() -> _IreeKernelRuntime:
    owner = _LOADED_MODEL_RUNTIME.get()
    target = selected_execution_target()
    if owner is not None:
        # An owner opened before a configuration selected another route never runs that route.
        if owner.target is not target:
            raise KernelError(
                KernelErrorCode.RUNTIME_FAILURE,
                "IREE execution owner belongs to another route's execution target",
            )
        return owner
    with _DEFAULT_RUNTIME_LOCK:
        if _DEFAULT_RUNTIME_CLOSED.is_set():
            raise KernelError(
                KernelErrorCode.RUNTIME_FAILURE,
                f"IREE {target.device_word} default runtime is closed",
            )
        if not _DEFAULT_RUNTIME:
            _DEFAULT_RUNTIME.append(_IreeKernelRuntime())
        if _DEFAULT_RUNTIME[0].target is not target:
            raise KernelError(
                KernelErrorCode.RUNTIME_FAILURE,
                "IREE default runtime belongs to another route's execution target",
            )
        return _DEFAULT_RUNTIME[0]


def _shutdown_default_runtime() -> None:
    """Close cached IREE objects before nanobind module finalization."""
    with _DEFAULT_RUNTIME_LOCK:
        if _DEFAULT_RUNTIME_CLOSED.is_set():
            return
        _DEFAULT_RUNTIME_CLOSED.set()
        runtimes = tuple(_DEFAULT_RUNTIME)
        _DEFAULT_RUNTIME.clear()
    for runtime in runtimes:
        runtime.close()


atexit.register(_shutdown_default_runtime)


def _query_runtime_identity() -> _IreeRuntimeIdentity:
    """Return facts from the same live IREE/HIP context used by every python_iree kernel."""
    return _default_runtime().identity()


def _query_runtime_selection() -> _IreeRuntimeSelection:
    """Return actual retained query bytes from the same process-local HAL context."""
    return _default_runtime().selection()


def compile_exported_stablehlo(module_text: str, compiler_arguments: Sequence[str]) -> bytes:
    """Compile one exported StableHLO text module through the pinned IREE compiler API."""
    return compiler_api().compile_str(module_text, extra_args=list(compiler_arguments))
