"""Backend-free immutable values and storage binding for LAYOUT-001."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

from kamerton_python_shared.data_type.storage import (
    LayoutTransformFields,
    TensorViewClass,
    canonical_row_major_strides,
    tensor_view_class_value,
)

from .finite_validation import DataTypeError

_U64_MAX = (1 << 64) - 1
_MAXIMUM_RANK = 8
_DTYPE_BIT_COUNTS = {
    "bf16": 16,
    "fp16": 16,
    "fp32": 32,
    "fp64": 64,
    "int8": 8,
    "uint32": 32,
    "uint64": 64,
    "uint8": 8,
}


def _checked_add(left: int, right: int, role: str) -> int:
    if left > _U64_MAX - right:
        raise DataTypeError(f"{role} overflows unsigned 64-bit arithmetic")
    return left + right


def _checked_multiply(left: int, right: int, role: str) -> int:
    if right != 0 and left > _U64_MAX // right:
        raise DataTypeError(f"{role} overflows unsigned 64-bit arithmetic")
    return left * right


def _require_permutation(value: object, rank: int, role: str) -> tuple[int, ...]:
    if type(value) is not tuple or len(value) != rank:
        raise DataTypeError(f"{role} must be a rank-matched exact tuple")
    if any(type(axis) is not int for axis in value) or set(value) != set(range(rank)):
        raise DataTypeError(f"{role} must be an exact axis permutation")
    return value


def _canonical_strides(dimensions: tuple[int, ...]) -> tuple[int, ...]:
    return canonical_row_major_strides(
        dimensions, partial(_checked_multiply, role="canonical tensor stride")
    )


def _require_dimensions(value: object, rank: int, role: str) -> tuple[int, ...]:
    if (
        type(value) is not tuple
        or len(value) != rank
        or any(type(dimension) is not int or not 1 <= dimension <= _U64_MAX for dimension in value)
    ):
        raise DataTypeError(f"{role} dimensions must be rank-matched positive u64 values")
    return value


def _element_count(dimensions: tuple[int, ...], role: str) -> int:
    count = 1
    for dimension in dimensions:
        count = _checked_multiply(count, dimension, role)
    return count


@dataclass(frozen=True, slots=True)
class NormalizedLayoutTransform(LayoutTransformFields):
    """Explicit source-axis and positive-step provenance."""

    def __post_init__(self) -> None:
        if type(self.source_axis_for_logical_axis) is not tuple:
            raise DataTypeError("transform source axes must be an exact tuple")
        rank = len(self.source_axis_for_logical_axis)
        if rank > _MAXIMUM_RANK:
            raise DataTypeError("transform rank must be in the inclusive range zero through eight")
        _require_permutation(
            self.source_axis_for_logical_axis,
            rank,
            "transform source axes",
        )
        if (
            type(self.step_elements) is not tuple
            or len(self.step_elements) != rank
            or any(
                type(step) is not int or not 1 <= step <= _U64_MAX for step in self.step_elements
            )
        ):
            raise DataTypeError("transform steps must be rank-matched positive u64 values")

    @classmethod
    def identity(cls, rank: int) -> NormalizedLayoutTransform:
        if type(rank) is not int or not 0 <= rank <= _MAXIMUM_RANK:
            raise DataTypeError("transform rank must be in the inclusive range zero through eight")
        axes = tuple(range(rank))
        return cls(axes, (1,) * rank)


def _snapshot_transform(value: object) -> NormalizedLayoutTransform:
    if type(value) is not NormalizedLayoutTransform:
        raise DataTypeError("tensor-view transform must use its exact type")
    try:
        return NormalizedLayoutTransform(
            value.source_axis_for_logical_axis,
            value.step_elements,
        )
    except AttributeError as error:
        raise DataTypeError("tensor-view transform has incomplete forged state") from error


def _validate_nonoverlap(
    dimensions: tuple[int, ...],
    strides: tuple[int, ...],
    offset: int,
    extent: int,
) -> None:
    maximum_address = offset
    varying_axes: list[int] = []
    for axis, (dimension, stride) in enumerate(zip(dimensions, strides, strict=True)):
        maximum_address = _checked_add(
            maximum_address,
            _checked_multiply(
                dimension - 1,
                stride,
                "tensor-view maximum address",
            ),
            "tensor-view maximum address",
        )
        if dimension > 1:
            varying_axes.append(axis)
    if maximum_address >= extent:
        raise DataTypeError("tensor-view maximum address exceeds storage")

    varying_axes.sort(key=lambda axis: (strides[axis], axis))
    covered_span = 1
    for axis in varying_axes:
        if strides[axis] < covered_span:
            raise DataTypeError("tensor view fails the deterministic nonoverlap proof")
        covered_span = _checked_add(
            covered_span,
            _checked_multiply(
                dimensions[axis] - 1,
                strides[axis],
                "tensor-view covered span",
            ),
            "tensor-view covered span",
        )
    if _checked_add(offset, covered_span, "tensor-view covered span") > extent:
        raise DataTypeError("tensor-view covered span exceeds storage")


@dataclass(frozen=True, slots=True)
class TensorViewDescriptor:
    """Complete validated backend-free LAYOUT-001 descriptor."""

    rank: int
    shape_dimensions: tuple[int, ...]
    strides_elements: tuple[int, ...]
    storage_offset_elements: int
    storage_extent_elements: int
    storage_identity: int
    axis_order: tuple[int, ...]
    transform: NormalizedLayoutTransform
    element_dtype: str

    def __post_init__(self) -> None:
        if type(self.rank) is not int or not 0 <= self.rank <= _MAXIMUM_RANK:
            raise DataTypeError(
                "tensor-view rank must be in the inclusive range zero through eight"
            )
        _require_dimensions(self.shape_dimensions, self.rank, "tensor-view")
        _element_count(self.shape_dimensions, "tensor-view element count")
        if (
            type(self.strides_elements) is not tuple
            or len(self.strides_elements) != self.rank
            or any(
                type(stride) is not int or not 1 <= stride <= _U64_MAX
                for stride in self.strides_elements
            )
        ):
            raise DataTypeError("tensor-view strides must be rank-matched positive u64 values")
        if (
            type(self.storage_offset_elements) is not int
            or not 0 <= self.storage_offset_elements <= _U64_MAX
        ):
            raise DataTypeError("tensor-view storage offset must be an exact u64")
        if (
            type(self.storage_extent_elements) is not int
            or not 1 <= self.storage_extent_elements <= _U64_MAX
        ):
            raise DataTypeError("tensor-view storage extent must be a positive exact u64")
        if type(self.storage_identity) is not int or not 1 <= self.storage_identity <= _U64_MAX:
            raise DataTypeError("tensor-view storage identity must be a positive exact u64")
        axis_order = _require_permutation(self.axis_order, self.rank, "tensor-view axis order")
        transform = _snapshot_transform(self.transform)
        if len(transform.source_axis_for_logical_axis) != self.rank:
            raise DataTypeError("tensor-view transform must match rank")
        if type(self.element_dtype) is not str or self.element_dtype not in _DTYPE_BIT_COUNTS:
            raise DataTypeError("tensor-view dtype is outside the closed registry")

        expected_axis_order = tuple(
            sorted(range(self.rank), key=lambda axis: (-self.strides_elements[axis], axis))
        )
        if axis_order != expected_axis_order:
            raise DataTypeError("tensor-view axis order disagrees with element strides")
        _validate_nonoverlap(
            self.shape_dimensions,
            self.strides_elements,
            self.storage_offset_elements,
            self.storage_extent_elements,
        )
        object.__setattr__(self, "transform", transform)

    @property
    def checked_element_count(self) -> int:
        return _element_count(self.shape_dimensions, "tensor-view element count")

    @classmethod
    def canonical(
        cls,
        dimensions: tuple[int, ...],
        storage_identity: int,
        element_dtype: str,
    ) -> TensorViewDescriptor:
        if type(dimensions) is not tuple:
            raise DataTypeError("canonical tensor dimensions must be an exact tuple")
        rank = len(dimensions)
        if rank > _MAXIMUM_RANK:
            raise DataTypeError("canonical tensor rank must be in the range zero through eight")
        _require_dimensions(dimensions, rank, "canonical tensor")
        count = _element_count(dimensions, "canonical tensor element count")
        strides = _canonical_strides(dimensions)
        axes = tuple(range(rank))
        return cls(
            rank=rank,
            shape_dimensions=dimensions,
            strides_elements=strides,
            storage_offset_elements=0,
            storage_extent_elements=count,
            storage_identity=storage_identity,
            axis_order=axes,
            transform=NormalizedLayoutTransform.identity(rank),
            element_dtype=element_dtype,
        )

    @property
    def view_class(self) -> TensorViewClass:
        canonical = self.strides_elements == _canonical_strides(self.shape_dimensions)
        return TensorViewClass(
            tensor_view_class_value(
                self.rank, canonical, self.storage_offset_elements, self.axis_order, self.transform
            )
        )

    def storage_index(self, logical_indices: tuple[int, ...]) -> int:
        if type(logical_indices) is not tuple or len(logical_indices) != self.rank:
            raise DataTypeError("tensor logical indices must be a rank-matched exact tuple")
        address = self.storage_offset_elements
        for axis, index in enumerate(logical_indices):
            if type(index) is not int or not 0 <= index < self.shape_dimensions[axis]:
                raise DataTypeError("tensor logical index is outside its dimension")
            address = _checked_add(
                address,
                _checked_multiply(index, self.strides_elements[axis], "tensor storage index"),
                "tensor storage index",
            )
        if address >= self.storage_extent_elements:
            raise DataTypeError("tensor storage index exceeds its authenticated extent")
        return address


def _snapshot_descriptor(value: object) -> TensorViewDescriptor:
    if type(value) is not TensorViewDescriptor:
        raise DataTypeError("tensor-view descriptor must use its exact type")
    try:
        return TensorViewDescriptor(
            rank=value.rank,
            shape_dimensions=value.shape_dimensions,
            strides_elements=value.strides_elements,
            storage_offset_elements=value.storage_offset_elements,
            storage_extent_elements=value.storage_extent_elements,
            storage_identity=value.storage_identity,
            axis_order=value.axis_order,
            transform=value.transform,
            element_dtype=value.element_dtype,
        )
    except AttributeError as error:
        raise DataTypeError("tensor-view descriptor has incomplete forged state") from error


@dataclass(frozen=True, slots=True)
class TensorView:
    """Immutable bit storage bound to one complete authenticated descriptor."""

    storage_bits: tuple[int, ...] = field(repr=False)
    descriptor: TensorViewDescriptor

    def __post_init__(self) -> None:
        if type(self.storage_bits) is not tuple:
            raise DataTypeError("tensor-view storage must be an exact immutable tuple")
        descriptor = _snapshot_descriptor(self.descriptor)
        if descriptor.storage_extent_elements != len(self.storage_bits):
            raise DataTypeError("tensor-view extent must equal the complete storage allocation")
        if descriptor.storage_identity != id(self.storage_bits):
            raise DataTypeError("tensor-view storage identity does not authenticate its allocation")
        maximum_bits = (1 << _DTYPE_BIT_COUNTS[descriptor.element_dtype]) - 1
        if any(
            type(value) is not int or not 0 <= value <= maximum_bits for value in self.storage_bits
        ):
            raise DataTypeError("tensor-view storage contains a value outside its exact dtype")
        object.__setattr__(self, "descriptor", descriptor)

    @classmethod
    def canonical(
        cls,
        storage_bits: tuple[int, ...],
        dimensions: tuple[int, ...],
        element_dtype: str,
    ) -> TensorView:
        if type(storage_bits) is not tuple:
            raise DataTypeError("canonical tensor storage must be an exact immutable tuple")
        descriptor = TensorViewDescriptor.canonical(
            dimensions,
            id(storage_bits),
            element_dtype,
        )
        return cls(storage_bits, descriptor)

    def value_at(self, logical_indices: tuple[int, ...]) -> int:
        return self.storage_bits[self.descriptor.storage_index(logical_indices)]


def _authenticated_tensor_view(value: object) -> TensorView:
    if type(value) is not TensorView:
        raise DataTypeError("tensor conversion requires an exact TensorView")
    try:
        return TensorView(value.storage_bits, value.descriptor)
    except AttributeError as error:
        raise DataTypeError("tensor view has incomplete forged state") from error
