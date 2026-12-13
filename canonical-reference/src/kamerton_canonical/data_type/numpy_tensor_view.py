"""Single NumPy admission boundary for semantic TensorView values."""

from collections.abc import Buffer
from dataclasses import dataclass
from typing import Final, cast, final

import numpy as np
from numpy.typing import NDArray

from ..configuration import ConfigurationError, TensorShape
from .errors import DataTypeError
from .tensor_view import (
    ElementDType,
    NormalizedLayoutTransform,
    StorageIdentity,
    TensorView,
    TensorViewClass,
    checked_u64_multiply,
)

_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF
_ADMISSION_TOKEN: Final[object] = object()


@final
@dataclass(frozen=True, slots=True, eq=False, init=False)
class NumPyTensorView:
    """Retain a read-only projection for a storage-owner-synchronized borrow lifetime."""

    descriptor: TensorView
    layout_class: TensorViewClass
    _borrowed_values: NDArray[np.generic]
    _storage_owner: object

    def __init__(
        self,
        *,
        descriptor: TensorView,
        layout_class: TensorViewClass,
        borrowed_values: NDArray[np.generic],
        storage_owner: object,
        admission_token: object,
    ) -> None:
        if admission_token is not _ADMISSION_TOKEN:
            raise DataTypeError("NumPyTensorView must be constructed by NumPy admission")
        object.__setattr__(self, "descriptor", descriptor)
        object.__setattr__(self, "layout_class", layout_class)
        object.__setattr__(self, "_borrowed_values", borrowed_values)
        object.__setattr__(self, "_storage_owner", storage_owner)

    @property
    def borrowed_values(self) -> NDArray[np.generic]:
        """Return a non-owning read-only projection; the original owner remains authoritative."""

        return self._borrowed_values


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _StorageBounds:
    owner: object
    origin_address: int
    extent_bytes: int


def _validated_memoryview_underlying_owner(view: memoryview) -> object:
    underlying_owner = view.obj
    underlying_type = type(underlying_owner)
    if underlying_type not in (np.ndarray, memoryview, bytes, bytearray):
        raise DataTypeError("NumPy memoryview has an unsupported underlying owner")
    if underlying_type is memoryview:
        underlying_buffer = cast(memoryview, underlying_owner)
    else:
        underlying_buffer = memoryview(underlying_owner)
    if (
        not view.contiguous
        or not underlying_buffer.contiguous
        or view.nbytes != underlying_buffer.nbytes
    ):
        raise DataTypeError("NumPy memoryview requires forbidden pointer rebasing")
    return underlying_owner


def _numpy_dtype(element_dtype: ElementDType) -> np.dtype[np.generic]:
    if type(element_dtype) is not ElementDType:
        raise DataTypeError("element_dtype must be an exact ElementDType")
    match element_dtype:
        case ElementDType.BINARY16:
            return np.dtype(np.float16)
        case ElementDType.BFLOAT16:
            raise DataTypeError("NumPy has no admitted native bf16 storage dtype")
        case ElementDType.BINARY32:
            return np.dtype(np.float32)
        case ElementDType.BINARY64:
            return np.dtype(np.float64)
        case ElementDType.UNSIGNED32:
            return np.dtype(np.uint32)


def _allocation_and_owner(
    array: NDArray[np.generic],
) -> tuple[NDArray[np.generic], object]:
    current: object = array
    allocation_array = array
    seen: set[int] = set()
    owner: object
    while True:
        current_type = type(current)
        if current_type not in (np.ndarray, memoryview, bytes, bytearray):
            raise DataTypeError("NumPy storage base chain has an unsupported terminal owner")
        current_identity = id(current)
        if current_identity in seen:
            raise DataTypeError("NumPy storage base chain is cyclic")
        seen.add(current_identity)
        if current_type is np.ndarray:
            current_array = cast(NDArray[np.generic], current)
            allocation_array = current_array
            base = current_array.base
            if base is None:
                owner = current_array
                break
            current = base
            continue
        if current_type is memoryview:
            current = _validated_memoryview_underlying_owner(cast(memoryview, current))
            continue
        if current_type in (bytes, bytearray):
            owner = current
            break
    return allocation_array, owner


def _validated_storage_owner(allocation_array: NDArray[np.generic], owner: object) -> object:
    if owner is allocation_array:
        return owner
    if type(owner) in (bytes, bytearray):
        owner_buffer = memoryview(cast(Buffer, owner))
    else:
        raise DataTypeError("NumPy storage uses forbidden implicit base-pointer rebasing")
    if not owner_buffer.contiguous or owner_buffer.nbytes != allocation_array.nbytes:
        raise DataTypeError("NumPy external storage cannot be bound without pointer rebasing")
    return owner


def _storage_bounds(array: NDArray[np.generic]) -> _StorageBounds:
    allocation_array, owner = _allocation_and_owner(array)

    if not bool(allocation_array.flags.c_contiguous or allocation_array.flags.f_contiguous):
        raise DataTypeError("NumPy storage origin cannot be established without pointer rebasing")
    owner = _validated_storage_owner(allocation_array, owner)
    extent_bytes = int(allocation_array.nbytes)
    if not 0 < extent_bytes <= _UINT64_MAXIMUM:
        raise DataTypeError("NumPy storage byte extent must be positive uint64")
    return _StorageBounds(
        owner=owner,
        origin_address=int(allocation_array.ctypes.data),
        extent_bytes=extent_bytes,
    )


def _element_strides(array: NDArray[np.generic]) -> tuple[int, ...]:
    strides_elements: list[int] = []
    for dimension, stride_bytes in zip(array.shape, array.strides, strict=True):
        if stride_bytes < 0:
            raise DataTypeError("negative strides are forbidden by LAYOUT-001 v1")
        if stride_bytes == 0:
            qualifier = "broadcast" if dimension > 1 else "zero"
            raise DataTypeError(f"{qualifier} strides are forbidden by LAYOUT-001 v1")
        if stride_bytes % array.itemsize != 0:
            raise DataTypeError("native byte stride is not an exact logical-element stride")
        stride_elements = stride_bytes // array.itemsize
        if stride_elements > _UINT64_MAXIMUM:
            raise DataTypeError("element stride exceeds unsigned 64-bit range")
        strides_elements.append(stride_elements)
    return tuple(strides_elements)


def _axis_order(strides_elements: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        sorted(range(len(strides_elements)), key=lambda axis: (-strides_elements[axis], axis))
    )


def _normalized_transform(
    shape: TensorShape,
    strides_elements: tuple[int, ...],
    axis_order: tuple[int, ...],
) -> NormalizedLayoutTransform:
    """Derive an adapter witness only; LAYOUT-001 selects no native provenance algorithm."""

    source_axes = [0] * shape.rank
    for source_axis, logical_axis in enumerate(axis_order):
        source_axes[logical_axis] = source_axis

    packed_strides = [0] * shape.rank
    next_stride = 1
    for logical_axis in reversed(axis_order):
        packed_strides[logical_axis] = next_stride
        next_stride = checked_u64_multiply(
            next_stride,
            shape.dimensions[logical_axis],
            "normalized transform packed stride",
        )
    steps: list[int] = []
    for stride, packed_stride in zip(strides_elements, packed_strides, strict=True):
        if stride == packed_stride:
            steps.append(1)
        else:
            quotient, remainder = divmod(stride, packed_stride)
            steps.append(quotient if remainder == 0 and quotient > 0 else stride)
    return NormalizedLayoutTransform(
        source_axis_for_logical_axis=tuple(source_axes),
        step_elements=tuple(steps),
    )


def _validated_read_only_borrow(value: NDArray[np.generic]) -> NDArray[np.generic]:
    borrowed_values = np.asarray(memoryview(value).toreadonly())
    if (
        type(borrowed_values) is not np.ndarray
        or borrowed_values.shape != value.shape
        or borrowed_values.strides != value.strides
        or borrowed_values.dtype != value.dtype
        or not np.shares_memory(value, borrowed_values)
        or borrowed_values.flags.writeable
    ):
        raise DataTypeError("NumPy read-only borrow did not preserve the exact zero-copy layout")
    return borrowed_values


def admit_numpy_tensor_view(value: object, element_dtype: ElementDType) -> NumPyTensorView:
    """Admit one NumPy array once, or refuse every expressible forbidden v1 view form."""

    if type(value) is not np.ndarray:
        raise DataTypeError("value must be an exact NumPy ndarray, never a binary layout tag")
    expected_dtype = _numpy_dtype(element_dtype)
    if value.dtype != expected_dtype:
        raise DataTypeError(
            f"NumPy dtype {value.dtype.name} does not match element dtype {element_dtype.value}"
        )
    if value.itemsize <= 0:
        raise DataTypeError("NumPy element width must be positive")
    try:
        shape = TensorShape(tuple(int(dimension) for dimension in value.shape))
    except ConfigurationError as error:
        raise DataTypeError(f"NumPy shape is not an admitted TensorShape: {error}") from error
    strides_elements = _element_strides(value)
    storage = _storage_bounds(value)
    view_address = int(value.ctypes.data)
    byte_offset = view_address - storage.origin_address
    if byte_offset < 0 or byte_offset % value.itemsize != 0:
        raise DataTypeError("NumPy view requires forbidden implicit base-pointer rebasing")
    storage_offset_elements = byte_offset // value.itemsize
    if storage.extent_bytes % value.itemsize != 0:
        raise DataTypeError("storage byte extent is not an exact logical-element extent")
    storage_extent_elements = storage.extent_bytes // value.itemsize
    axis_order = _axis_order(strides_elements)
    descriptor = TensorView(
        shape=shape,
        strides_elements=strides_elements,
        storage_offset_elements=storage_offset_elements,
        storage_extent_elements=storage_extent_elements,
        storage_identity=StorageIdentity(f"numpy-allocation:{id(storage.owner):x}"),
        axis_order=axis_order,
        transform=_normalized_transform(shape, strides_elements, axis_order),
        element_dtype=element_dtype,
    )
    borrowed_values = _validated_read_only_borrow(value)
    return NumPyTensorView(
        descriptor=descriptor,
        layout_class=descriptor.view_class,
        borrowed_values=borrowed_values,
        storage_owner=storage.owner,
        admission_token=_ADMISSION_TOKEN,
    )
