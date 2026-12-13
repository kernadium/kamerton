# One cohesive JAX storage adapter; owner=JAX
"""JAX allocation, device, layout, and pointer mechanics behind TensorView."""

from __future__ import annotations

import ctypes
from collections.abc import Buffer, Mapping
from typing import NoReturn, Protocol, cast

import jax
import jax.numpy as jnp
from kamerton_python_shared.data_type.storage import TensorViewClass

from kamerton_jax.data_type.element_data_type import ElementDataType
from kamerton_jax.data_type.layout import (
    MAXIMUM_TENSOR_RANK,
    NormalizedLayoutTransform,
    TensorViewError,
    TensorViewErrorCode,
    canonical_row_major_strides,
    checked_element_count,
)
from kamerton_jax.data_type.tensor_view import (
    StorageIdentity,
    TensorView,
    TensorViewDescriptor,
    _admit_backend_binding,
    _borrow_backend_binding,
    _borrow_data_type_operation_port,
)

from . import autotune_runtime, compilation, data_type_backend, execution_device, host_array_dtype

_JAX_DTYPES = {
    jnp.dtype("float32"): ElementDataType.FP32,
    jnp.dtype("float64"): ElementDataType.FP64,
    jnp.dtype("float16"): ElementDataType.FP16,
    jnp.dtype("bfloat16"): ElementDataType.BF16,
    jnp.dtype("uint8"): ElementDataType.UINT8,
    jnp.dtype("int8"): ElementDataType.INT8,
    jnp.dtype("uint32"): ElementDataType.UINT32,
    jnp.dtype("uint64"): ElementDataType.UINT64,
}
_DLPACK_CAPSULE_NAME = b"dltensor"
# Specified: DLPack's DLDeviceType codes for kDLCPU and kDLROCM.
_DLPACK_CPU_DEVICE_TYPE = 1
_DLPACK_ROCM_DEVICE_TYPE = 10
_DLPACK_BFLOAT_CODE = 4
_DLPACK_BFLOAT_BITS = 16
_DLPACK_SINGLE_LANE = 1
_RANK_TWO = 2
_RANK_TWO_TRANSPOSE = NormalizedLayoutTransform((1, 0), (1, 1))


class _DLPackDevice(ctypes.Structure):
    _fields_ = (("device_type", ctypes.c_int), ("device_id", ctypes.c_int))


class _DLPackDataType(ctypes.Structure):
    _fields_ = (
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    )


class _DLPackTensor(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.c_void_p),
        ("device", _DLPackDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLPackDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    )


class _DLPackManagedTensor(ctypes.Structure):
    _fields_ = (
        ("dl_tensor", _DLPackTensor),
        ("manager_context", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    )


_capsule_name = ctypes.pythonapi.PyCapsule_GetName
_capsule_name.argtypes = (ctypes.py_object,)
_capsule_name.restype = ctypes.c_char_p
_capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_pointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
_capsule_pointer.restype = ctypes.c_void_p


class _DLPackDeviceType(Protocol):
    @property
    def name(self) -> str: ...


class _RuntimeArraySurface(Protocol):
    @property
    def __cuda_array_interface__(self) -> Mapping[str, object]: ...

    def __dlpack_device__(self) -> tuple[_DLPackDeviceType, int]: ...

    def __dlpack__(self) -> object: ...


def admit_array(array: object, transform: NormalizedLayoutTransform) -> TensorView:
    """Capture and authenticate one single-device JAX array without copying it."""

    framework_array = _require_array(array)
    compilation.process_phase()
    autotune_runtime.prepare_gpu_array(framework_array, jax.config)
    descriptor = _capture_descriptor(framework_array, transform)
    return _admit_backend_binding(
        framework_array,
        data_type_backend.operation_port(
            data_type_backend.TensorViewBackendFunctions(
                reauthenticate_view=reauthenticate_view,
                logical_array=logical_array,
                is_rank_two_transpose=is_rank_two_transpose,
                is_route_device=is_route_device,
                admit_array=admit_array,
                same_device=same_device,
            )
        ),
        descriptor,
    )


def admit_host_array(values: object) -> TensorView:
    """Copy host fixture values to the selected JAX device and authenticate the result."""

    host_array_dtype.require_available(values)
    array = _require_array(jax.device_put(values))
    host_array_dtype.require_preserved(values, array)
    return admit_array(array, NormalizedLayoutTransform.identity(array.ndim))


def admit_host_array_on_device(values: object, device_anchor: TensorView) -> TensorView:
    """Copy one host-owned value into fresh storage on an authenticated anchor device."""

    host_array_dtype.require_available(values)
    reauthenticate_view(device_anchor)
    device = _single_device(logical_array(device_anchor))
    array = _require_array(jax.device_put(values, device=device, may_alias=False))
    host_array_dtype.require_preserved(values, array)
    array.block_until_ready()
    reauthenticate_view(device_anchor)
    return admit_array(array, NormalizedLayoutTransform.identity(array.ndim))


def exact_x64_host_dtypes_enabled() -> bool:
    """Return whether JAX can preserve explicit FP64 and UINT64 host owners."""

    return bool(jax.config.x64_enabled)


def transpose_rank_two(view: TensorView) -> TensorView:
    """Borrow one canonical rank-two owner through a zero-copy logical transpose."""

    reauthenticate_view(view)
    descriptor = view.descriptor
    if descriptor.rank != _RANK_TWO:
        raise TensorViewError(
            TensorViewErrorCode.INVALID_RANK,
            "rank-two transpose requires exactly two logical axes",
        )
    if descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_DEVICE_LAYOUT,
            "rank-two transpose currently accepts only one canonical physical owner",
        )
    array = logical_array(view)
    transposed_descriptor = _capture_rank_two_transpose_descriptor(array)
    return _admit_backend_binding(
        array,
        _borrow_data_type_operation_port(view),
        transposed_descriptor,
    )


def is_rank_two_transpose(view: TensorView) -> bool:
    """Return whether a view is the exact admitted zero-copy rank-two transpose."""

    if type(view) is not TensorView:
        return False
    try:
        array = logical_array(view)
        return view.descriptor == _capture_rank_two_transpose_descriptor(array)
    except TensorViewError, TypeError:
        return False


def reauthenticate_view(view: TensorView) -> None:
    """Recheck an admitted allocation immediately before device execution."""

    if type(view) is not TensorView:
        raise TypeError("view must remain an exact admitted TensorView")
    array = logical_array(view)
    observed = _capture_descriptor(array, view.descriptor.transform)
    if observed == view.descriptor:
        return
    if view.descriptor.rank == _RANK_TWO and (
        _capture_rank_two_transpose_descriptor(array) == view.descriptor
    ):
        return
    raise TensorViewError(
        TensorViewErrorCode.DESCRIPTOR_MISMATCH,
        "live JAX allocation differs from its admitted descriptor",
    )


def logical_array(view: TensorView) -> jax.Array:
    """Borrow the physical JAX owner only inside the engine adapter boundary."""

    return _require_array(_borrow_backend_binding(view))


def same_device(left: TensorView, right: TensorView) -> bool:
    """Return whether two authenticated views inhabit the same exact device."""

    return _device_key(logical_array(left)) == _device_key(logical_array(right))


def is_rocm_device(view: TensorView) -> bool:
    """Bind direct execution to an actual ROCm DLPack device, never a label."""

    device_kind, _ = _device_key(logical_array(view))
    return device_kind == "kDLROCM"


def selected_execution_device() -> execution_device.ExecutionDevice:
    """Return the device class the admitted route selected for this process."""

    return execution_device.selected_execution_device()


def is_route_device(view: TensorView) -> bool:
    """Bind execution to the selected route's actual DLPack device; ROCm keeps its predicate."""

    device = selected_execution_device()
    if device is execution_device.ROCM_DEVICE:
        return is_rocm_device(view)
    return _device_key(logical_array(view))[0] == device.dlpack_device_kind


def buffer_pointer(view: TensorView) -> int:
    """Return one adapter-internal pointer solely for storage identity checks."""

    return int(logical_array(view).unsafe_buffer_pointer())


def device_identity(view: TensorView) -> tuple[str, int]:
    """Return the runtime-reported DLPack device kind and ordinal."""

    return _device_key(logical_array(view))


def copy_to_host(view: TensorView) -> object:
    """Copy an authenticated result to host memory for external verification."""

    result: object = jax.device_get(logical_array(view))
    return result


def fresh_device_copy(array: object) -> jax.Array:
    """Copy one JAX array on its current device without permitting aliasing."""

    framework_array = _require_array(array)
    return _require_array(
        jax.device_put(
            framework_array,
            device=_single_device(framework_array),
            may_alias=False,
        )
    )


def _capture_descriptor(
    array: jax.Array,
    transform: NormalizedLayoutTransform,
) -> TensorViewDescriptor:
    shape_dimensions = tuple(int(dimension) for dimension in array.shape)
    if array.ndim > MAXIMUM_TENSOR_RANK or (
        len(transform.source_axis_for_logical_axis) != array.ndim
    ):
        raise TensorViewError(
            TensorViewErrorCode.INVALID_RANK,
            "array and transform ranks must match within [0, 8]",
        )
    element_count = checked_element_count(shape_dimensions)
    strides_elements = canonical_row_major_strides(shape_dimensions)
    device_kind, device_id = _device_key(array)
    pointer = int(array.unsafe_buffer_pointer())
    _require_canonical_storage(
        array,
        strides_elements,
        pointer,
        device_kind,
        device_id,
    )
    try:
        element_dtype = _JAX_DTYPES[jnp.dtype(array.dtype)]
    except KeyError as error:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "JAX dtype has no closed Kamerton identifier",
        ) from error
    return TensorViewDescriptor(
        rank=array.ndim,
        shape_dimensions=shape_dimensions,
        strides_elements=strides_elements,
        storage_offset_elements=0,
        storage_extent_elements=element_count,
        storage_identity=StorageIdentity._capture((device_kind, device_id, pointer)),
        axis_order=tuple(range(array.ndim)),
        transform=transform,
        element_dtype=element_dtype,
    )


def _capture_rank_two_transpose_descriptor(array: jax.Array) -> TensorViewDescriptor:
    physical = _capture_descriptor(array, NormalizedLayoutTransform.identity(array.ndim))
    if physical.rank != _RANK_TWO:
        raise TensorViewError(
            TensorViewErrorCode.INVALID_RANK,
            "rank-two transpose requires exactly two physical axes",
        )
    first_dimension, second_dimension = physical.shape_dimensions
    first_stride, second_stride = physical.strides_elements
    return TensorViewDescriptor(
        rank=_RANK_TWO,
        shape_dimensions=(second_dimension, first_dimension),
        strides_elements=(second_stride, first_stride),
        storage_offset_elements=physical.storage_offset_elements,
        storage_extent_elements=physical.storage_extent_elements,
        storage_identity=physical.storage_identity,
        axis_order=(1, 0),
        transform=_RANK_TWO_TRANSPOSE,
        element_dtype=physical.element_dtype,
    )


def _require_canonical_storage(
    array: jax.Array,
    strides_elements: tuple[int, ...],
    pointer: int,
    device_kind: str,
    device_id: int,
) -> None:
    expected_byte_strides = tuple(stride * array.dtype.itemsize for stride in strides_elements)
    if device_kind == "kDLCPU":
        if jnp.dtype(array.dtype) == jnp.dtype("bfloat16"):
            # JAX CPU BF16 storage exposes no Python buffer; DLPack still describes it exactly.
            _require_bfloat16_dlpack_storage(
                array, strides_elements, pointer, (_DLPACK_CPU_DEVICE_TYPE, device_id)
            )
            return
        view = memoryview(cast(Buffer, array))
        if view.strides is None:
            _unsupported_layout()
        actual_strides = tuple(int(stride) for stride in view.strides)
        if (
            not view.c_contiguous
            or view.shape != array.shape
            or actual_strides != expected_byte_strides
        ):
            _unsupported_layout()
        return
    if device_kind == "kDLROCM":
        try:
            interface = cast(_RuntimeArraySurface, array).__cuda_array_interface__
        except AttributeError, NotImplementedError:
            _require_bfloat16_dlpack_storage(
                array, strides_elements, pointer, (_DLPACK_ROCM_DEVICE_TYPE, device_id)
            )
            return
        data = cast(tuple[int, bool], interface.get("data"))
        strides_value = interface.get("strides")
        actual_strides = (
            expected_byte_strides
            if strides_value is None
            else tuple(int(stride) for stride in cast(tuple[int, ...], strides_value))
        )
        if (
            interface.get("shape") != array.shape
            or data[0] != pointer
            or actual_strides != expected_byte_strides
        ):
            _unsupported_layout()
        return
    _unsupported_layout()


def _require_bfloat16_dlpack_storage(
    array: jax.Array,
    strides_elements: tuple[int, ...],
    pointer: int,
    device: tuple[int, int],
) -> None:
    """Authenticate BF16 storage through its DLPack descriptor on the stated device type/ordinal."""
    device_type, device_id = device
    if jnp.dtype(array.dtype) != jnp.dtype("bfloat16"):
        _unsupported_layout()
    capsule = cast(_RuntimeArraySurface, array).__dlpack__()
    capsule_name = _capsule_name(capsule)
    if capsule_name != _DLPACK_CAPSULE_NAME:
        _unsupported_layout()
    managed_pointer = _capsule_pointer(capsule, _DLPACK_CAPSULE_NAME)
    if managed_pointer is None:
        _unsupported_layout()
    tensor = ctypes.cast(
        managed_pointer,
        ctypes.POINTER(_DLPackManagedTensor),
    ).contents.dl_tensor
    shape = tuple(int(tensor.shape[axis]) for axis in range(tensor.ndim))
    strides = (
        strides_elements
        if not tensor.strides
        else tuple(int(tensor.strides[axis]) for axis in range(tensor.ndim))
    )
    data_pointer = int(tensor.data or 0) + int(tensor.byte_offset)
    if (
        tensor.device.device_type != device_type
        or tensor.device.device_id != device_id
        or tensor.ndim != array.ndim
        or tensor.dtype.code != _DLPACK_BFLOAT_CODE
        or tensor.dtype.bits != _DLPACK_BFLOAT_BITS
        or tensor.dtype.lanes != _DLPACK_SINGLE_LANE
        or shape != array.shape
        or strides != strides_elements
        or tensor.byte_offset != 0
        or data_pointer != pointer
    ):
        _unsupported_layout()


def _device_key(array: jax.Array) -> tuple[str, int]:
    _single_device(array)
    device_type, device_id = cast(_RuntimeArraySurface, array).__dlpack_device__()
    device_kind = device_type.name
    if type(device_kind) is not str or type(device_id) is not int:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_BACKEND_BINDING,
            "JAX array exposes no exact DLPack device identity",
        )
    return device_kind, device_id


def _single_device(array: jax.Array) -> jax.Device:
    devices = array.devices()
    if not array.is_fully_addressable or len(devices) != 1:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_BACKEND_BINDING,
            "only one fully addressable JAX device is accepted",
        )
    return next(iter(devices))


def _require_array(value: object) -> jax.Array:
    if not isinstance(value, jax.Array):
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_BACKEND_BINDING,
            "binding must be an exact JAX Array",
        )
    return value


def _unsupported_layout() -> NoReturn:
    raise TensorViewError(
        TensorViewErrorCode.UNSUPPORTED_DEVICE_LAYOUT,
        "JAX allocation is not authenticated canonical row-major storage",
    )
