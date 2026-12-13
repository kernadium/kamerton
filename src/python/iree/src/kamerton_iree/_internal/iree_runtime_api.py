"""Narrow typed boundary over the pinned external IREE array-upload API.

These protocols describe borrowed vendor objects, not project replacement arrays,
devices or execution. The returned data binds the actual vendor class/function. No device
enumeration, context creation, compiler invocation or upload occurs at admission.
"""

from __future__ import annotations

import functools
import inspect
from importlib.metadata import version
from types import ModuleType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ..kernels.native_ports import (
        NativeArrayUpload,
        NativeDeviceArray,
        NativeMetadataModule,
        NativeRuntimeModule,
        RuntimeArrayApi,
    )

# The pinned runtime version; any other installed version is refused.
_RUNTIME_VERSION = "3.14.0"
_UPLOAD_PARAMETERS = (
    "device",
    "a",
    "dtype",
    "implicit_host_transfer",
    "memory_type",
    "allowed_usage",
    "element_type",
)


def _admit_runtime_api(
    runtime: ModuleType, array_interop: ModuleType, binding: ModuleType
) -> RuntimeArrayApi:
    """Validate the selected API exports/signature without executing any native operation."""
    array = getattr(runtime, "DeviceArray", None)
    device = getattr(runtime, "HalDevice", None)
    upload = getattr(runtime, "asdevicearray", None)
    if (
        type(array) is not type
        or array is not getattr(array_interop, "DeviceArray", None)
        or array.__module__ != "iree.runtime.array_interop"
        or not isinstance(getattr(array, "dtype", None), property)
        or not isinstance(getattr(array, "shape", None), property)
        or not callable(getattr(array, "to_host", None))
        or device is not getattr(binding, "HalDevice", None)
        or not isinstance(device, type)
        or upload is not getattr(array_interop, "asdevicearray", None)
        or not callable(upload)
    ):
        raise RuntimeError("pinned IREE runtime array/HAL exports changed")
    signature = inspect.signature(upload)
    if tuple(signature.parameters) != _UPLOAD_PARAMETERS:
        raise RuntimeError("pinned IREE asdevicearray signature changed")
    transfer = signature.parameters["implicit_host_transfer"]
    if transfer.kind is not inspect.Parameter.KEYWORD_ONLY or transfer.default is not False:
        raise RuntimeError("pinned IREE upload no longer defaults to explicit host transfer")
    return RuntimeArrayApi(
        cast("type[NativeDeviceArray]", array), cast("NativeArrayUpload", upload)
    )


@functools.cache
def runtime_api() -> RuntimeArrayApi:
    """Borrow only the pinned genuine runtime; no fake arrays, fallback or vendor edits.

    Admission runs once per process: the imported runtime cannot change while the process runs,
    and the installed-version read it starts with parses package metadata from disk. A refusal
    is not cached, so every later borrow is refused again.
    """
    if version("iree-base-runtime") != _RUNTIME_VERSION:
        raise RuntimeError("python_iree runtime differs from the selected existing exact version")
    import iree.runtime._binding as binding
    from iree import runtime
    from iree.runtime import array_interop

    return _admit_runtime_api(
        runtime,
        array_interop,
        binding,
    )


def _admit_kernel_runtime_api(runtime: ModuleType) -> NativeRuntimeModule:
    """Validate actual factory exports; host surrogates prove only admission behavior."""
    module = getattr(runtime, "VmModule", None)
    if (
        not callable(getattr(runtime, "get_driver", None))
        or not isinstance(getattr(runtime, "Config", None), type)
        or not isinstance(getattr(runtime, "SystemContext", None), type)
        or not isinstance(module, type)
        or not callable(getattr(module, "copy_buffer", None))
    ):
        raise RuntimeError("pinned IREE runtime factory exports changed")
    return cast("NativeRuntimeModule", runtime)


@functools.cache
def kernel_runtime_api() -> NativeRuntimeModule:
    """Borrow the genuine pinned factory exports without invoking any of them."""
    runtime_api()
    from iree import runtime

    return _admit_kernel_runtime_api(runtime)


def _admit_metadata_runtime_api(runtime: ModuleType) -> NativeMetadataModule:
    """Inspect metadata export shape only; do not construct/read a native buffer."""
    fields = (
        ("HalElementType", ("FLOAT_32", "BFLOAT_16", "UINT_8", "UINT_32")),
        ("MemoryType", ("DEVICE_LOCAL",)),
        ("BufferUsage", ("DISPATCH_STORAGE",)),
    )
    for namespace, members in fields:
        owner = getattr(runtime, namespace, None)
        if owner is None or any(
            not callable(getattr(getattr(owner, name, None), "__int__", None)) for name in members
        ):
            raise RuntimeError("pinned IREE runtime metadata exports changed")
    return cast("NativeMetadataModule", runtime)


@functools.cache
def metadata_runtime_api() -> NativeMetadataModule:
    """Reuse exact selected array admission, then borrow the genuine metadata exports."""
    runtime_api()
    from iree import runtime

    return _admit_metadata_runtime_api(runtime)


# The kernels facade imports the borrowed API functions above. Bind its record
# only after those functions exist, so either first-import order is well defined.
if not TYPE_CHECKING:
    from ..kernels.native_ports import RuntimeArrayApi
