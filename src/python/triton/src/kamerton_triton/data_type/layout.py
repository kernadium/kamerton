"""Closed LAYOUT-001 transform, view-class, and refusal values."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from kamerton_python_shared.data_type.storage import (
    LayoutTransformFields,
    TensorViewClass,
    TensorViewMetadataError,
    canonical_row_major_strides,
    tensor_view_class_value,
)

MAXIMUM_TENSOR_RANK = 8
MAXIMUM_UNSIGNED_64 = (1 << 64) - 1


class TensorViewErrorCode(StrEnum):
    """Stable typed reasons for refusing a tensor-view descriptor."""

    RANK_OUT_OF_RANGE = "rank_out_of_range"
    DESCRIPTOR_RANK_MISMATCH = "descriptor_rank_mismatch"
    DIMENSION_OUT_OF_RANGE = "dimension_out_of_range"
    STRIDE_OUT_OF_RANGE = "stride_out_of_range"
    STORAGE_OFFSET_OUT_OF_RANGE = "storage_offset_out_of_range"
    STORAGE_EXTENT_OUT_OF_RANGE = "storage_extent_out_of_range"
    INVALID_AXIS_ORDER = "invalid_axis_order"
    AXIS_ORDER_MISMATCH = "axis_order_mismatch"
    INVALID_TRANSFORM = "invalid_transform"
    TRANSFORM_STRIDE_MISMATCH = "transform_stride_mismatch"
    ADDRESS_OVERFLOW = "address_overflow"
    OUT_OF_BOUNDS = "out_of_bounds"
    OVERLAPPING_ELEMENTS = "overlapping_elements"
    UNSUPPORTED_TENSOR_LAYOUT = "unsupported_tensor_layout"
    UNSUPPORTED_TENSOR_TRANSFORM = "unsupported_tensor_transform"
    UNSUPPORTED_ELEMENT_DTYPE = "unsupported_element_dtype"
    SHAPE_MISMATCH = "shape_mismatch"
    STRIDES_MISMATCH = "strides_mismatch"
    STORAGE_OFFSET_MISMATCH = "storage_offset_mismatch"
    STORAGE_EXTENT_MISMATCH = "storage_extent_mismatch"
    STORAGE_IDENTITY_MISMATCH = "storage_identity_mismatch"
    ELEMENT_DTYPE_MISMATCH = "element_dtype_mismatch"


class TensorViewError(TensorViewMetadataError[TensorViewErrorCode]):
    """A TensorView descriptor or its framework allocation failed admission."""

    def __init__(self, code: TensorViewErrorCode, message: str) -> None:
        super().__init__(code, message)


@dataclass(frozen=True, slots=True)
class NormalizedLayoutTransform(LayoutTransformFields):
    """One source-axis permutation and positive logical-axis step vector."""

    def __post_init__(self) -> None:
        if (
            type(self.source_axis_for_logical_axis) is not tuple
            or type(self.step_elements) is not tuple
            or len(self.source_axis_for_logical_axis) != len(self.step_elements)
            or len(self.source_axis_for_logical_axis) > MAXIMUM_TENSOR_RANK
        ):
            _refuse(
                TensorViewErrorCode.INVALID_TRANSFORM,
                "layout transform vectors must be equal-rank immutable tuples",
            )
        _require_permutation(
            self.source_axis_for_logical_axis,
            TensorViewErrorCode.INVALID_TRANSFORM,
            "source axes",
        )
        if any(
            type(step) is not int or not 1 <= step <= MAXIMUM_UNSIGNED_64
            for step in self.step_elements
        ):
            _refuse(
                TensorViewErrorCode.INVALID_TRANSFORM,
                "layout transform steps must be positive unsigned-64 integers",
            )

    @classmethod
    def identity(cls, rank: int) -> NormalizedLayoutTransform:
        """Construct the exact identity transform for an admitted rank."""

        _require_rank(rank)
        return cls(tuple(range(rank)), (1,) * rank)


def _refuse(code: TensorViewErrorCode, message: str) -> None:
    raise TensorViewError(code, message)


def _require_rank(rank: int) -> None:
    if type(rank) is not int or not 0 <= rank <= MAXIMUM_TENSOR_RANK:
        _refuse(TensorViewErrorCode.RANK_OUT_OF_RANGE, "tensor rank must be in [0, 8]")


def _require_permutation(
    axes: tuple[int, ...],
    code: TensorViewErrorCode,
    role: str,
) -> None:
    if any(type(axis) is not int for axis in axes) or tuple(sorted(axes)) != tuple(
        range(len(axes))
    ):
        _refuse(code, f"{role} must be an exact axis permutation")


def _checked_add(left: int, right: int) -> int:
    if left > MAXIMUM_UNSIGNED_64 - right:
        _refuse(TensorViewErrorCode.ADDRESS_OVERFLOW, "tensor address addition overflowed u64")
    return left + right


def _checked_multiply(left: int, right: int) -> int:
    if right and left > MAXIMUM_UNSIGNED_64 // right:
        _refuse(
            TensorViewErrorCode.ADDRESS_OVERFLOW,
            "tensor address multiplication overflowed u64",
        )
    return left * right


def _canonical_row_major_strides(shape_dimensions: tuple[int, ...]) -> tuple[int, ...]:
    return canonical_row_major_strides(shape_dimensions, _checked_multiply)


def _slowest_to_fastest_axis_order(strides_elements: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        sorted(range(len(strides_elements)), key=lambda axis: (-strides_elements[axis], axis))
    )


def _classify_view(
    shape_dimensions: tuple[int, ...],
    strides_elements: tuple[int, ...],
    storage_offset_elements: int,
    axis_order: tuple[int, ...],
    transform: NormalizedLayoutTransform,
) -> TensorViewClass:
    canonical = strides_elements == _canonical_row_major_strides(shape_dimensions)
    return TensorViewClass(
        tensor_view_class_value(
            len(axis_order), canonical, storage_offset_elements, axis_order, transform
        )
    )
