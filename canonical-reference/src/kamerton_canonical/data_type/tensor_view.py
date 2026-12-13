"""Stdlib-only semantic TensorView descriptor governed by ARCH-001 and LAYOUT-001."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, final

from ..configuration import TensorShape
from .errors import DataTypeError

_UINT64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_MAXIMUM_RANK: Final = 8


class ElementDType(StrEnum):
    """Current NUMERICS-001 and GRAPH-001 tensor element identities."""

    BINARY16 = "fp16"
    BFLOAT16 = "bf16"
    BINARY32 = "fp32"
    BINARY64 = "fp64"
    UNSIGNED32 = "uint32"


class TensorViewClass(StrEnum):
    """The four closed LAYOUT-001 public-v1 view classes."""

    CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR = "contiguous_zero_offset_row_major"
    TRANSPOSED_OR_PERMUTED_ZERO_OFFSET = "transposed_or_permuted_zero_offset"
    OFFSET_CONTIGUOUS = "offset_contiguous"
    STRIDED_NONCONTIGUOUS = "strided_noncontiguous"


def _require_u64(value: object, role: str, *, positive: bool = False) -> int:
    minimum = 1 if positive else 0
    if type(value) is not int or not minimum <= value <= _UINT64_MAXIMUM:
        qualifier = "positive " if positive else ""
        raise DataTypeError(f"{role} must be a {qualifier}unsigned 64-bit integer")
    return value


def _checked_add(left: int, right: int, role: str) -> int:
    if left > _UINT64_MAXIMUM - right:
        raise DataTypeError(f"{role} overflows unsigned 64-bit arithmetic")
    return left + right


def checked_u64_multiply(left: int, right: int, role: str) -> int:
    """Multiply two already-validated u64 values without host-integer widening semantics."""

    if left != 0 and right > _UINT64_MAXIMUM // left:
        raise DataTypeError(f"{role} overflows unsigned 64-bit arithmetic")
    return left * right


def checked_byte_count(element_count: int, bytes_per_element: int) -> int:
    """Return a LAYOUT-001 byte count with checked unsigned 64-bit multiplication."""

    checked_count = _require_u64(element_count, "element_count", positive=True)
    checked_width = _require_u64(bytes_per_element, "bytes_per_element", positive=True)
    return checked_u64_multiply(checked_count, checked_width, "tensor byte count")


@final
@dataclass(frozen=True, slots=True)
class StorageIdentity:
    """Hold an opaque identity whose equality denotes one bounded storage allocation."""

    value: str

    def __post_init__(self) -> None:
        if (
            type(self.value) is not str
            or not self.value
            or any(character.isspace() or not character.isprintable() for character in self.value)
        ):
            raise DataTypeError("storage_identity must be a nonempty printable token")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NormalizedLayoutTransform:
    """Carry the exact source-axis permutation and positive logical-axis steps."""

    source_axis_for_logical_axis: tuple[int, ...]
    step_elements: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.source_axis_for_logical_axis) is not tuple:
            raise DataTypeError("transform source axes must be an immutable tuple")
        if type(self.step_elements) is not tuple:
            raise DataTypeError("transform steps must be an immutable tuple")
        if len(self.source_axis_for_logical_axis) != len(self.step_elements):
            raise DataTypeError("transform axes and steps must have equal lengths")
        rank = len(self.source_axis_for_logical_axis)
        if any(type(axis) is not int for axis in self.source_axis_for_logical_axis) or set(
            self.source_axis_for_logical_axis
        ) != set(range(rank)):
            raise DataTypeError("transform source axes must be an exact axis permutation")
        for step in self.step_elements:
            _require_u64(step, "transform step", positive=True)

    @property
    def is_identity(self) -> bool:
        """Return whether both the permutation and every step are identity values."""

        return self.source_axis_for_logical_axis == tuple(
            range(len(self.source_axis_for_logical_axis))
        ) and all(step == 1 for step in self.step_elements)

    @property
    def has_nonidentity_permutation(self) -> bool:
        """Return whether a logical axis maps to a different source axis."""

        return self.source_axis_for_logical_axis != tuple(
            range(len(self.source_axis_for_logical_axis))
        )


def identity_transform(rank: int) -> NormalizedLayoutTransform:
    """Return the exact identity transform for a validated rank."""

    if type(rank) is not int or not 0 <= rank <= _MAXIMUM_RANK:
        raise DataTypeError("transform rank must be in [0,8]")
    axes = tuple(range(rank))
    return NormalizedLayoutTransform(
        source_axis_for_logical_axis=axes,
        step_elements=(1,) * rank,
    )


def canonical_row_major_strides(shape: TensorShape) -> tuple[int, ...]:
    """Derive canonical element strides without duplicating shape authority."""

    if type(shape) is not TensorShape:
        raise DataTypeError("shape must be an exact TensorShape")
    strides = [0] * shape.rank
    next_stride = 1
    for axis in range(shape.rank - 1, -1, -1):
        strides[axis] = next_stride
        next_stride = checked_u64_multiply(
            next_stride, shape.dimensions[axis], "canonical row-major stride"
        )
    return tuple(strides)


def _axis_order_for_strides(strides_elements: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        sorted(range(len(strides_elements)), key=lambda axis: (-strides_elements[axis], axis))
    )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TensorView:
    """Describe one immutable non-owning tensor borrow without retaining physical storage."""

    shape: TensorShape
    strides_elements: tuple[int, ...]
    storage_offset_elements: int
    storage_extent_elements: int
    storage_identity: StorageIdentity
    axis_order: tuple[int, ...]
    transform: NormalizedLayoutTransform
    element_dtype: ElementDType

    def __post_init__(self) -> None:
        if type(self.shape) is not TensorShape:
            raise DataTypeError("TensorView shape must be an exact TensorShape")
        self._validate_shape_projection()
        self._validate_strides()
        _require_u64(self.storage_offset_elements, "storage_offset_elements")
        _require_u64(self.storage_extent_elements, "storage_extent_elements", positive=True)
        if type(self.storage_identity) is not StorageIdentity:
            raise DataTypeError("storage_identity must be an exact StorageIdentity")
        self._validate_axis_order()
        if type(self.transform) is not NormalizedLayoutTransform:
            raise DataTypeError("transform must be an exact NormalizedLayoutTransform")
        if len(self.transform.source_axis_for_logical_axis) != self.shape.rank:
            raise DataTypeError("transform rank must equal TensorShape rank")
        if type(self.element_dtype) is not ElementDType:
            raise DataTypeError("element_dtype must be an exact ElementDType")
        self._validate_bounds_and_nonoverlap()

    @property
    def view_class(self) -> TensorViewClass:
        """Return the single class selected by the ordered LAYOUT-001 predicates."""

        return classify_tensor_view(self)

    def _validate_shape_projection(self) -> None:
        element_count = 1
        for dimension in self.shape.dimensions:
            element_count = checked_u64_multiply(
                element_count, dimension, "TensorShape projected element count"
            )
        if element_count != self.shape.checked_element_count:
            raise DataTypeError("TensorShape checked element count does not match its dimensions")

    def _validate_strides(self) -> None:
        if type(self.strides_elements) is not tuple:
            raise DataTypeError("strides_elements must be an immutable element-stride tuple")
        if len(self.strides_elements) != self.shape.rank:
            raise DataTypeError("element-stride count must equal TensorShape rank")
        for stride in self.strides_elements:
            _require_u64(stride, "element stride", positive=True)

    def _validate_axis_order(self) -> None:
        if type(self.axis_order) is not tuple:
            raise DataTypeError("axis_order must be an immutable tuple")
        if any(type(axis) is not int for axis in self.axis_order):
            raise DataTypeError("axis_order must contain integer axes")
        if set(self.axis_order) != set(range(self.shape.rank)):
            raise DataTypeError("axis_order must be an exact axis permutation")
        if self.axis_order != _axis_order_for_strides(self.strides_elements):
            raise DataTypeError("axis_order must be ordered slowest-changing to fastest-changing")

    def _validate_bounds_and_nonoverlap(self) -> None:
        maximum_address = self.storage_offset_elements
        for dimension, stride in zip(self.shape.dimensions, self.strides_elements, strict=True):
            contribution = checked_u64_multiply(dimension - 1, stride, "maximum address product")
            maximum_address = _checked_add(maximum_address, contribution, "maximum address")
        if maximum_address >= self.storage_extent_elements:
            raise DataTypeError("TensorView maximum address exceeds storage extent")

        covered_span = 1
        varying_axes = sorted(
            (axis for axis, dimension in enumerate(self.shape.dimensions) if dimension > 1),
            key=lambda axis: (self.strides_elements[axis], axis),
        )
        for axis in varying_axes:
            stride = self.strides_elements[axis]
            if stride < covered_span:
                raise DataTypeError("TensorView fails the conservative nonoverlap proof")
            contribution = checked_u64_multiply(
                self.shape.dimensions[axis] - 1, stride, "covered-span product"
            )
            covered_span = _checked_add(covered_span, contribution, "covered span")
        ending_span = _checked_add(
            self.storage_offset_elements, covered_span, "storage-offset covered span"
        )
        if ending_span > self.storage_extent_elements:
            raise DataTypeError("TensorView covered span exceeds storage extent")


def classify_tensor_view(view: TensorView) -> TensorViewClass:
    """Classify one validated descriptor by the ordered four-class LAYOUT-001 rule."""

    if type(view) is not TensorView:
        raise DataTypeError("view must be an exact TensorView")
    identity_axes = tuple(range(view.shape.rank))
    canonical_strides = canonical_row_major_strides(view.shape)
    if (
        view.storage_offset_elements == 0
        and view.axis_order == identity_axes
        and view.transform.is_identity
        and view.strides_elements == canonical_strides
    ):
        return TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    if view.storage_offset_elements == 0 and (
        view.axis_order != identity_axes or view.transform.has_nonidentity_permutation
    ):
        return TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
    if (
        view.storage_offset_elements != 0
        and view.transform.is_identity
        and view.strides_elements == canonical_strides
    ):
        return TensorViewClass.OFFSET_CONTIGUOUS
    return TensorViewClass.STRIDED_NONCONTIGUOUS
