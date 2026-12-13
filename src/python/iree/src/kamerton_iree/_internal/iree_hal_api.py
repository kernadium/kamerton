"""Narrow borrowed pinned HAL staging-read exports and single-semaphore host readback."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from types import ModuleType
from typing import Any, Protocol, SupportsInt, cast

import numpy as np
from numpy.typing import NDArray

from ..kernels.native_ports import (
    NativeDeviceArray,
    NativeHalBuffer,
    NativeHalDevice,
    NativeHalFence,
    NativeHalFenceFactory,
    NativeHalSemaphore,
)
from .iree_runtime_api import runtime_api


class NativeStagingMemoryTypes(Protocol):
    HOST_VISIBLE: SupportsInt
    HOST_LOCAL: SupportsInt
    DEVICE_VISIBLE: SupportsInt


class NativeStagingBufferUsages(Protocol):
    TRANSFER_TARGET: SupportsInt
    MAPPING_SCOPED: SupportsInt


class NativeStagingReadModule(Protocol):
    """Borrowed vendor HAL fence and flag exports for staging-buffer host reads."""

    DeviceArray: type[NativeDeviceArray]
    HalFence: NativeHalFenceFactory
    MemoryType: NativeStagingMemoryTypes
    BufferUsage: NativeStagingBufferUsages


def _admit_staging_read_api(runtime: ModuleType, binding: ModuleType) -> NativeStagingReadModule:
    """Validate pinned HAL fence, device queue_copy, and flag exports without native execution."""
    fence = getattr(runtime, "HalFence", None)
    device = getattr(runtime, "HalDevice", None)
    if (
        not isinstance(fence, type)
        or fence is not getattr(binding, "HalFence", None)
        or not callable(getattr(fence, "create_at", None))
        or not callable(getattr(fence, "wait", None))
        or not isinstance(device, type)
        or device is not getattr(binding, "HalDevice", None)
        or not callable(getattr(device, "queue_copy", None))
        or not callable(getattr(device, "create_semaphore", None))
    ):
        raise RuntimeError("pinned IREE HAL staging-read exports changed")
    flag_fields = (
        ("MemoryType", ("HOST_VISIBLE", "HOST_LOCAL", "DEVICE_VISIBLE")),
        ("BufferUsage", ("TRANSFER_TARGET", "MAPPING_SCOPED")),
    )
    for namespace, members in flag_fields:
        owner = getattr(runtime, namespace, None)
        if owner is None or any(
            not callable(getattr(getattr(owner, name, None), "__int__", None)) for name in members
        ):
            raise RuntimeError("pinned IREE HAL staging-read flag exports changed")
    return cast(NativeStagingReadModule, runtime)


@functools.cache
def staging_read_runtime_api() -> NativeStagingReadModule:
    """Reuse pinned version/array admission, then borrow genuine HAL staging-read exports."""
    runtime_api()
    import iree.runtime._binding as binding
    from iree import runtime

    return _admit_staging_read_api(runtime, binding)


def _buffer_is_host_mappable(
    source: NativeHalBuffer,
    host_visible: int,
    mapping_scoped: int,
) -> bool:
    return (int(source.memory_type()) & host_visible) == host_visible and (
        int(source.allowed_usage()) & mapping_scoped
    ) == mapping_scoped


def _finalize_host_array(
    copied: NDArray[Any], raw_dtype: object, override_dtype: object
) -> NDArray[Any]:
    if override_dtype is not None and override_dtype != raw_dtype:
        return copied.astype(cast(Any, override_dtype), order="C", copy=True)
    return copied


def _read_device_batch_via_staging(
    batch: Sequence[tuple[int, NativeHalDevice, NativeHalBuffer, tuple[int, ...], object, object]],
    api: NativeStagingReadModule,
    results: list[NDArray[Any] | None],
) -> None:
    device = batch[0][1]
    stagings: list[NativeHalBuffer] = []
    allocated: NativeHalBuffer | None = None
    staged: NativeHalBuffer | None = None
    source: NativeHalBuffer | None = None
    semaphore: NativeHalSemaphore | None = None
    final_fence: NativeHalFence | None = None
    try:
        semaphore = device.create_semaphore(0)
        memory_type = int(api.MemoryType.HOST_LOCAL) | int(api.MemoryType.DEVICE_VISIBLE)
        allowed_usage = int(api.BufferUsage.TRANSFER_TARGET) | int(api.BufferUsage.MAPPING_SCOPED)
        for step_index, (_idx, _dev, source, _shape, _raw_dt, _ovr_dt) in enumerate(batch):
            allocated = device.allocator.allocate_buffer(
                memory_type=memory_type,
                allowed_usage=allowed_usage,
                allocation_size=source.byte_length(),
            )
            stagings.append(allocated)
            device.queue_copy(
                source,
                allocated,
                wait_semaphores=api.HalFence.create_at(semaphore, step_index),
                signal_semaphores=api.HalFence.create_at(semaphore, step_index + 1),
            )
        allocated = None
        source = None
        final_fence = api.HalFence.create_at(semaphore, len(batch))
        if not final_fence.wait():
            raise RuntimeError("IREE HAL staging copy fence wait did not signal")
        for staged, (index, _dev, _src, shape, raw_dtype, override_dtype) in zip(
            stagings, batch, strict=True
        ):
            mapped = staged.map()
            try:
                copied = np.array(mapped.asarray(shape, raw_dtype), copy=True, order="C")
            finally:
                del mapped
            results[index] = _finalize_host_array(copied, raw_dtype, override_dtype)
    finally:
        # Release transient HAL handles in reverse dependency order before returning or
        # raising, so an exception traceback frame cannot pin them in a GC cycle with
        # the parent HalDevice.
        final_fence = None
        semaphore = None
        allocated = None
        staged = None
        source = None
        stagings.clear()
        del final_fence, semaphore, allocated, staged, source, stagings, device


def read_device_arrays_batched(arrays: Sequence[NativeDeviceArray]) -> tuple[NDArray[Any], ...]:
    """Read multiple DeviceArrays using at most one HAL fence wait per device.

    Host-mappable buffers map directly without staging. Non-host-mappable device buffers on
    the same HAL device chain their staging copies on one semaphore so callers pay one fence
    wait for the entire batch rather than one blocking host sync per array.
    """
    if not arrays:
        return ()
    api = staging_read_runtime_api()
    host_visible = int(api.MemoryType.HOST_VISIBLE)
    mapping_scoped = int(api.BufferUsage.MAPPING_SCOPED)
    results: list[NDArray[Any] | None] = [None] * len(arrays)
    pending_by_device: dict[
        int, list[tuple[int, NativeHalDevice, NativeHalBuffer, tuple[int, ...], object, object]]
    ] = {}
    batch: (
        list[tuple[int, NativeHalDevice, NativeHalBuffer, tuple[int, ...], object, object]] | None
    ) = None
    try:
        for index, array in enumerate(arrays):
            buffer_view = array._buffer_view
            source = buffer_view.get_buffer()
            raw_dtype = array._get_raw_dtype()
            override_dtype = array._override_dtype
            shape = tuple(buffer_view.shape)
            if _buffer_is_host_mappable(source, host_visible, mapping_scoped):
                mapped = buffer_view.map()
                try:
                    copied = np.array(mapped.asarray(shape, raw_dtype), copy=True, order="C")
                finally:
                    del mapped
                results[index] = _finalize_host_array(copied, raw_dtype, override_dtype)
            else:
                device = array._device
                pending_by_device.setdefault(id(device), []).append(
                    (index, device, source, shape, raw_dtype, override_dtype)
                )
            del source, buffer_view
        for batch in pending_by_device.values():
            _read_device_batch_via_staging(batch, api, results)
    finally:
        for pending in pending_by_device.values():
            pending.clear()
        pending_by_device.clear()
        batch = None
        del batch
    return tuple(cast(NDArray[Any], item) for item in results)


def read_device_array_to_host(array: NativeDeviceArray) -> NDArray[Any]:
    """Read one DeviceArray into fresh C-contiguous host storage without host-memory import."""
    return read_device_arrays_batched((array,))[0]
