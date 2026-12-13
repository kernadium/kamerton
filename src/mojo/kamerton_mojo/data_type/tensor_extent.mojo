"""Stdlib-only checked tensor extents; no configuration or graph dependency."""

from kamerton_mojo.data_type.errors import DataTypeError


def checked_add_u64[
    ErrorType: Movable & Deinitable
](
    left: UInt64, right: UInt64, var overflow_error: ErrorType
) raises ErrorType -> UInt64:
    if left > UInt64.MAX - right:
        raise overflow_error^
    return left + right


def checked_multiply_u64[
    ErrorType: Movable & Deinitable
](
    left: UInt64, right: UInt64, var overflow_error: ErrorType
) raises ErrorType -> UInt64:
    if left != 0 and right > UInt64.MAX // left:
        raise overflow_error^
    return left * right


struct TensorExtent(Movable):
    """Rank-zero-through-eight positive dimensions and checked element count."""

    var _dimensions: List[UInt64]
    var _checked_element_count: UInt64

    def __init__(out self, dimensions: List[UInt64]) raises DataTypeError:
        if len(dimensions) > 8:
            raise DataTypeError.unsupported_view
        var element_count = UInt64(1)
        for dimension in dimensions:
            if dimension == 0:
                raise DataTypeError.unsupported_view
            element_count = checked_multiply_u64(
                element_count, dimension, DataTypeError.unsupported_view
            )
        self._dimensions = dimensions.copy()
        self._checked_element_count = element_count

    def copy(self) raises DataTypeError -> Self:
        return Self(self._dimensions)

    def rank(self) -> UInt8:
        return UInt8(len(self._dimensions))

    def dimensions(self) -> List[UInt64]:
        return self._dimensions.copy()

    def checked_element_count(self) -> UInt64:
        return self._checked_element_count
