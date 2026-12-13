"""BDD controls for configuration-free tensor dimension admission."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type.tensor_extent import TensorExtent


def _extent(dimensions: List[UInt64]) raises -> TensorExtent:
    try:
        return TensorExtent(dimensions)
    except error:
        raise Error("unexpected_extent_refusal:" + error.identifier())


def _copy_extent(value: TensorExtent) raises -> TensorExtent:
    try:
        return value.copy()
    except error:
        raise Error("unexpected_extent_copy_refusal:" + error.identifier())


def _refusal(dimensions: List[UInt64]) raises -> String:
    try:
        _ = TensorExtent(dimensions)
    except error:
        return error.identifier()
    raise Error("expected_extent_refusal_missing")


def test_should_preserve_scalar_extent_when_rank_is_zero() raises:
    # Given: the existing scalar rank-zero dimension convention.
    var dimensions = List[UInt64]()
    # When: the data-type facade admits those raw dimensions without configuration.
    var extent = _extent(dimensions)
    # Then: scalar rank and element count remain zero and one, respectively.
    assert_equal(extent.rank(), 0)
    assert_equal(extent.checked_element_count(), 1)


def test_should_own_dimension_copies_when_caller_lists_change() raises:
    # Given: a valid two-dimensional shape.
    var dimensions = List[UInt64]()
    dimensions.append(2)
    dimensions.append(3)
    var extent = _extent(dimensions)
    # When: the caller list and a returned dimension list are independently edited.
    dimensions[0] = 7
    var returned = extent.dimensions()
    returned[1] = 11
    var copied = _copy_extent(extent)
    # Then: both retained extents preserve the original dimensions and count.
    assert_equal(extent.dimensions()[0], 2)
    assert_equal(copied.dimensions()[1], 3)
    assert_equal(extent.checked_element_count(), 6)
    assert_equal(copied.checked_element_count(), 6)


def test_should_refuse_invalid_extent_when_rank_or_positive_product_bounds_fail() raises:
    # Given: the existing rank-eight maximum, positive dimensions and UInt64 product bound.
    var excessive_rank = List[UInt64](capacity=9)
    for _ in range(9):
        excessive_rank.append(1)
    var zero_dimension = List[UInt64]()
    zero_dimension.append(2)
    zero_dimension.append(0)
    var product_overflow = List[UInt64]()
    product_overflow.append(UInt64.MAX)
    product_overflow.append(2)
    # When: each invalid raw dimension list reaches the data-type boundary.
    var rank_refusal = _refusal(excessive_rank)
    var zero_refusal = _refusal(zero_dimension)
    var overflow_refusal = _refusal(product_overflow)
    # Then: no invalid extent is published and the existing view refusal is retained.
    assert_equal(rank_refusal, "unsupported_view")
    assert_equal(zero_refusal, "unsupported_view")
    assert_equal(overflow_refusal, "unsupported_view")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
