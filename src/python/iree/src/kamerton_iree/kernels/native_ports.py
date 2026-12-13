"""Kernel-owned structural contracts for borrowed native IREE results and storage.

These types describe vendor objects; they never construct replacements, perform
transfers or admit engine registries. The native adapter authenticates the actual
classes, functions and SDK identity before any operation is borrowed.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, SupportsInt

import numpy as np
from numpy.typing import NDArray


class NativeMappedMemory(Protocol):
    """Borrowed mapped HAL memory view used only to copy bytes into host storage."""

    def asarray(self, shape: Sequence[int], dtype: object) -> NDArray[Any]: ...


class NativeHalBuffer(Protocol):
    """Authenticated resident-buffer metadata and staging-read mapping hooks."""

    @property
    def ref(self) -> object: ...

    def memory_type(self) -> SupportsInt: ...

    def allowed_usage(self) -> SupportsInt: ...

    def byte_length(self) -> int: ...

    def map(self) -> NativeMappedMemory: ...


class NativeHalAllocator(Protocol):
    """Actual allocator method used by uniform-state and staging-read adapters."""

    def allocate_buffer(
        self, memory_type: int, allowed_usage: int, allocation_size: int
    ) -> NativeHalBuffer: ...


class NativeHalSemaphore(Protocol):
    """The actual selected binding returns bool; its shipped pyi incorrectly says None."""

    def wait(self, payload: int) -> bool: ...


class NativeHalFence(Protocol):
    """Borrowed native HAL fence handle used to wait on staging transfers.

    The actual selected binding returns bool; its shipped pyi incorrectly says None.
    """

    def wait(self, timeout: int | None = None, deadline: int | None = None) -> bool: ...


class NativeHalFenceFactory(Protocol):
    """Borrowed native HalFence class exporting ``create_at``."""

    def create_at(self, semaphore: NativeHalSemaphore, value: int) -> NativeHalFence: ...


class NativeHalDevice(Protocol):
    """Borrowed native HAL allocation and queue owner."""

    @property
    def allocator(self) -> NativeHalAllocator: ...

    def create_semaphore(self, initial_value: int) -> NativeHalSemaphore: ...

    def queue_copy(
        self,
        source_buffer: NativeHalBuffer,
        target_buffer: NativeHalBuffer,
        wait_semaphores: NativeHalFence,
        signal_semaphores: NativeHalFence,
    ) -> None: ...


class NativeHalBufferView(Protocol):
    @property
    def element_type(self) -> SupportsInt: ...

    @property
    def byte_length(self) -> int: ...

    @property
    def shape(self) -> Sequence[int]: ...

    def get_buffer(self) -> NativeHalBuffer: ...

    def map(self) -> NativeMappedMemory: ...


class NativeDeviceArray(Protocol):
    """Only metadata/readback used by these graph/cache owner annotations."""

    @property
    def dtype(self) -> np.dtype[Any]: ...

    @property
    def shape(self) -> Sequence[int]: ...

    _device: NativeHalDevice
    _buffer_view: NativeHalBufferView
    _override_dtype: np.dtype[Any] | None
    _get_raw_dtype: Callable[[], np.dtype[Any]]

    def to_host(self) -> NDArray[Any]: ...


class NativeElementTypes(Protocol):
    FLOAT_32: SupportsInt
    BFLOAT_16: SupportsInt
    UINT_8: SupportsInt
    UINT_32: SupportsInt


class NativeMemoryTypes(Protocol):
    DEVICE_LOCAL: SupportsInt


class NativeBufferUsages(Protocol):
    DISPATCH_STORAGE: SupportsInt


class NativeMetadataModule(Protocol):
    """Genuine class/enum exports, never a structural substitute for native identity."""

    DeviceArray: type[NativeDeviceArray]
    HalElementType: NativeElementTypes
    MemoryType: NativeMemoryTypes
    BufferUsage: NativeBufferUsages


type NativeVmReturn = NativeDeviceArray | tuple[NativeDeviceArray, ...] | list[NativeDeviceArray]


class NativeVmFunction(Protocol):
    """Borrowed heterogeneous VM call; owner checks every returned array/status."""

    def __call__(self, *arguments: object) -> NativeVmReturn: ...


class NativeBoundModule(Protocol):
    """Vendor dynamic exported function lookup, not a project dispatch table."""

    def __getattr__(self, name: str) -> NativeVmFunction: ...


class NativeBoundModules(Protocol):
    @property
    def module(self) -> NativeBoundModule: ...

    def __getattr__(self, name: str) -> NativeBoundModule: ...


class NativeSystemContext(Protocol):
    @property
    def instance(self) -> object: ...

    @property
    def modules(self) -> NativeBoundModules: ...

    def add_vm_module(self, module: object) -> None: ...


class NativeRuntimeConfig(Protocol):
    @property
    def device(self) -> NativeHalDevice: ...


class NativeHalDriver(Protocol):
    def query_available_devices(self) -> list[Mapping[str, object]]: ...

    def create_device(self, device_id: object) -> NativeHalDevice: ...


class NativeVmModuleFactory(Protocol):
    def copy_buffer(self, instance: object, payload: bytes) -> object: ...


class NativeConfigFactory(Protocol):
    def __call__(self, *, device: NativeHalDevice) -> NativeRuntimeConfig: ...


class NativeContextFactory(Protocol):
    def __call__(self, *, config: NativeRuntimeConfig | None) -> NativeSystemContext: ...


class NativeRuntimeModule(Protocol):
    """Only the actual vendor factory/lookup operations used by the runtime owner."""

    VmModule: NativeVmModuleFactory
    Config: NativeConfigFactory
    SystemContext: NativeContextFactory

    def get_driver(self, driver_name: str) -> NativeHalDriver: ...


class NativeArrayUpload(Protocol):
    """The existing external upload function, not a project implementation."""

    def __call__(
        self,
        device: NativeHalDevice,
        array: NDArray[Any],
        /,
        *,
        implicit_host_transfer: bool = False,
        memory_type: SupportsInt = ...,
        allowed_usage: SupportsInt = ...,
    ) -> NativeDeviceArray: ...


@dataclass(frozen=True, slots=True)
class RuntimeArrayApi:
    """Borrow genuine vendor objects; never wrap or replace the array/device itself."""

    device_array_type: type[NativeDeviceArray]
    upload: NativeArrayUpload
