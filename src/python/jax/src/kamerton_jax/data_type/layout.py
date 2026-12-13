"""Backend-free LAYOUT-001 values needed by the first JAX direct subset."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from kamerton_python_shared.data_type.storage import (
    LayoutTransformFields,
    TensorViewMetadataError,
)
from kamerton_python_shared.data_type.storage import (
    canonical_row_major_strides as shared_row_major_strides,
)

MAXIMUM_TENSOR_RANK = 8
MAXIMUM_UNSIGNED_64 = (1 << 64) - 1


class TensorViewErrorCode(StrEnum):
    """Stable typed tensor admission refusals."""

    INVALID_RANK = "invalid_rank"
    INVALID_SHAPE = "invalid_shape"
    INVALID_TRANSFORM = "invalid_transform"
    UNSUPPORTED_ELEMENT_DTYPE = "unsupported_element_dtype"
    UNSUPPORTED_BACKEND_BINDING = "unsupported_backend_binding"
    UNSUPPORTED_DEVICE_LAYOUT = "unsupported_device_layout"
    DESCRIPTOR_MISMATCH = "descriptor_mismatch"


class TensorViewError(TensorViewMetadataError[TensorViewErrorCode]):
    """A JAX allocation could not be authenticated as a TensorView."""

    def __init__(self, code: TensorViewErrorCode, message: str) -> None:
        super().__init__(code, message)


@dataclass(frozen=True, slots=True)
class NormalizedLayoutTransform(LayoutTransformFields):
    """One source-axis permutation and positive logical-axis step vector."""

    def __post_init__(self) -> None:
        self.require_metadata(
            MAXIMUM_TENSOR_RANK,
            MAXIMUM_UNSIGNED_64,
            lambda message: TensorViewError(TensorViewErrorCode.INVALID_TRANSFORM, message),
        )

    @classmethod
    def identity(cls, rank: int) -> NormalizedLayoutTransform:
        """Construct an identity transform for one valid rank."""

        if type(rank) is not int or not 0 <= rank <= MAXIMUM_TENSOR_RANK:
            raise TensorViewError(TensorViewErrorCode.INVALID_RANK, "rank must be in [0, 8]")
        return cls(tuple(range(rank)), (1,) * rank)


def canonical_row_major_strides(shape_dimensions: tuple[int, ...]) -> tuple[int, ...]:
    """Derive canonical row-major element strides with checked u64 arithmetic."""

    return shared_row_major_strides(shape_dimensions, _checked_stride_product)


def _checked_stride_product(stride: int, dimension: int) -> int:
    if dimension > MAXIMUM_UNSIGNED_64 // stride:
        raise TensorViewError(TensorViewErrorCode.INVALID_SHAPE, "shape extent overflowed u64")
    return stride * dimension


def checked_element_count(shape_dimensions: tuple[int, ...]) -> int:
    """Validate positive dimensions and compute their checked u64 product."""

    if type(shape_dimensions) is not tuple or any(
        type(dimension) is not int or not 1 <= dimension <= MAXIMUM_UNSIGNED_64
        for dimension in shape_dimensions
    ):
        raise TensorViewError(
            TensorViewErrorCode.INVALID_SHAPE,
            "shape dimensions must be positive unsigned-64 integers",
        )
    count = 1
    for dimension in shape_dimensions:
        if dimension > MAXIMUM_UNSIGNED_64 // count:
            raise TensorViewError(TensorViewErrorCode.INVALID_SHAPE, "element count overflowed u64")
        count *= dimension
    return count
