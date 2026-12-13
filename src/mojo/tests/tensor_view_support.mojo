"""Typed tensor-view fixtures shared by the Mojo kernel and graph tests."""

from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import TensorShape
from kamerton_mojo.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
)


def _data_type(identifier: String) raises -> ElementDataType:
    try:
        return ElementDataType.from_identifier(identifier)
    except error:
        raise Error("unexpected_data_type_refusal:" + error.identifier())


def _shape(dimensions: List[UInt64]) raises -> TensorShape:
    try:
        return TensorShape(dimensions)
    except error:
        raise Error("unexpected_shape_refusal:" + error.identifier())


def _fp32_bits(values: List[Float32]) -> List[UInt64]:
    var result = List[UInt64](capacity=len(values))
    for value in values:
        result.append(UInt64(bitcast[DType.uint32](value)))
    return result^


def _bf16_bits(values: List[Float32]) -> List[UInt64]:
    var result = List[UInt64](capacity=len(values))
    for value in values:
        result.append(UInt64(bitcast[DType.uint32](value) >> 16))
    return result^


def _bf16_bits_u16(values: List[UInt64]) -> List[UInt16]:
    var result = List[UInt16](capacity=len(values))
    for value in values:
        result.append(UInt16(value))
    return result^


def _transform(
    axes: List[UInt8], steps: List[UInt64]
) raises -> NormalizedLayoutTransform:
    try:
        return NormalizedLayoutTransform(axes, steps)
    except error:
        raise Error("unexpected_transform_refusal:" + error.identifier())


def _contiguous(
    var storage_bits: List[UInt64],
    dimensions: List[UInt64],
    element_data_type: ElementDataType,
) raises -> TensorView:
    var shape = _shape(dimensions)
    try:
        return TensorView.contiguous(
            storage_bits^, shape.dimensions(), element_data_type
        )
    except error:
        raise Error("unexpected_view_refusal:" + error.identifier())


def _view_with_steps(
    var storage_bits: List[UInt64],
    dimensions: List[UInt64],
    strides: List[UInt64],
    storage_offset: UInt64,
    axis_order: List[UInt8],
    transform_axes: List[UInt8],
    steps: List[UInt64],
    element_data_type: ElementDataType,
) raises -> TensorView:
    var transform = _transform(transform_axes, steps)
    var shape = _shape(dimensions)
    var extent = UInt64(len(storage_bits))
    try:
        return TensorView(
            storage_bits^,
            shape.dimensions(),
            strides,
            storage_offset,
            extent,
            axis_order,
            transform,
            element_data_type,
        )
    except error:
        raise Error("unexpected_view_refusal:" + error.identifier())


def _view(
    var storage_bits: List[UInt64],
    dimensions: List[UInt64],
    strides: List[UInt64],
    storage_offset: UInt64,
    axis_order: List[UInt8],
    transform_axes: List[UInt8],
    element_data_type: ElementDataType,
) raises -> TensorView:
    var steps = List[UInt64](capacity=len(transform_axes))
    for _ in transform_axes:
        steps.append(1)
    return _view_with_steps(
        storage_bits^,
        dimensions,
        strides,
        storage_offset,
        axis_order,
        transform_axes,
        steps,
        element_data_type,
    )


@fieldwise_init
struct _LayoutViewCases(Movable):
    """One 2x2 FP32 operand in each LAYOUT-001 view class."""

    var contiguous: TensorView
    var transposed: TensorView
    var offset: TensorView
    var strided: TensorView


def _layout_view_cases(
    values: List[Float32], fp32: ElementDataType
) raises -> _LayoutViewCases:
    """Store the same four row-major logical values in every view class.

    Transposed storage is column-major; the offset view skips one leading
    99 sentinel and the strided view skips one 99 sentinel between rows.
    """
    var contiguous = _contiguous(
        _fp32_bits(values), [UInt64(2), UInt64(2)], fp32
    )
    var transposed = _view(
        _fp32_bits([values[0], values[2], values[1], values[3]]),
        [UInt64(2), UInt64(2)],
        [UInt64(1), UInt64(2)],
        0,
        [UInt8(1), UInt8(0)],
        [UInt8(1), UInt8(0)],
        fp32,
    )
    var offset = _view(
        _fp32_bits([Float32(99), values[0], values[1], values[2], values[3]]),
        [UInt64(2), UInt64(2)],
        [UInt64(2), UInt64(1)],
        1,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        fp32,
    )
    var strided = _view(
        _fp32_bits([values[0], values[1], Float32(99), values[2], values[3]]),
        [UInt64(2), UInt64(2)],
        [UInt64(3), UInt64(1)],
        0,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        fp32,
    )
    return _LayoutViewCases(contiguous^, transposed^, offset^, strided^)


def _assert_layout_view_pair_cases[
    assert_pair: def(TensorView, TensorView, String, String) raises thin -> None
](first: _LayoutViewCases, second: _LayoutViewCases) raises:
    assert_pair(
        first.contiguous,
        second.contiguous,
        "contiguous_zero_offset_row_major",
        "contiguous_zero_offset_row_major",
    )
    assert_pair(
        first.transposed,
        second.contiguous,
        "transposed_or_permuted_zero_offset",
        "contiguous_zero_offset_row_major",
    )
    assert_pair(
        first.offset,
        second.contiguous,
        "offset_contiguous",
        "contiguous_zero_offset_row_major",
    )
    assert_pair(
        first.strided,
        second.contiguous,
        "strided_noncontiguous",
        "contiguous_zero_offset_row_major",
    )
    assert_pair(
        first.contiguous,
        second.transposed,
        "contiguous_zero_offset_row_major",
        "transposed_or_permuted_zero_offset",
    )
    assert_pair(
        first.contiguous,
        second.offset,
        "contiguous_zero_offset_row_major",
        "offset_contiguous",
    )
    assert_pair(
        first.contiguous,
        second.strided,
        "contiguous_zero_offset_row_major",
        "strided_noncontiguous",
    )


def _assert_list_equal[
    ElementType: Equatable & Writable
](actual: List[ElementType], expected: List[ElementType]) raises:
    assert_equal(len(actual), len(expected))
    for index in range(len(actual)):
        assert_equal(actual[index], expected[index])


def _assert_bits(actual: List[UInt64], expected: List[UInt64]) raises:
    _assert_list_equal(actual, expected)


def _transposed_fp32(
    values: List[Float32],
    rows: Int,
    columns: Int,
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view(
        _fp32_bits(values),
        [UInt64(rows), UInt64(columns)],
        [UInt64(1), UInt64(rows)],
        0,
        [UInt8(1), UInt8(0)],
        [UInt8(1), UInt8(0)],
        element_data_type,
    )


def _offset_fp32_vector(
    values: List[Float32],
    count: Int,
    offset: Int,
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view(
        _fp32_bits(values),
        [UInt64(count)],
        [UInt64(1)],
        UInt64(offset),
        [UInt8(0)],
        [UInt8(0)],
        element_data_type,
    )


def _offset_fp32_matrix(
    values: List[Float32],
    rows: Int,
    columns: Int,
    offset: Int,
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view(
        _fp32_bits(values),
        [UInt64(rows), UInt64(columns)],
        [UInt64(columns), UInt64(1)],
        UInt64(offset),
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        element_data_type,
    )


def _strided_fp32_vector(
    values: List[Float32],
    count: Int,
    stride: Int,
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view(
        _fp32_bits(values),
        [UInt64(count)],
        [UInt64(stride)],
        0,
        [UInt8(0)],
        [UInt8(0)],
        element_data_type,
    )


def _strided_fp32_matrix(
    values: List[Float32],
    rows: Int,
    columns: Int,
    row_stride: Int,
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view(
        _fp32_bits(values),
        [UInt64(rows), UInt64(columns)],
        [UInt64(row_stride), UInt64(1)],
        0,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        element_data_type,
    )


@fieldwise_init
struct _RankConflict2dViews(Movable):
    var fp32: ElementDataType
    var bf16: ElementDataType
    var rank_one: TensorView
    var fp32_one: TensorView
    var fp32_two: TensorView
    var bf16_one: TensorView


def _rank_conflict_2d_views() raises -> _RankConflict2dViews:
    var fp32 = _data_type("fp32")
    var bf16 = _data_type("bf16")
    var rank_one = _contiguous(_fp32_bits([1]), [UInt64(1)], fp32)
    var fp32_one = _contiguous(_fp32_bits([1]), [UInt64(1), UInt64(1)], fp32)
    var fp32_two = _contiguous(_fp32_bits([1, 1]), [UInt64(1), UInt64(2)], fp32)
    var bf16_one = _contiguous([UInt64(0x3F80)], [UInt64(1), UInt64(1)], bf16)
    return _RankConflict2dViews(
        fp32^, bf16^, rank_one^, fp32_one^, fp32_two^, bf16_one^
    )


def _assert_fp32_scalar_within_ulp(
    actual_bits: List[UInt64],
    expected_binary64: Float64,
    max_ulp: UInt64,
) raises:
    """Compare one non-negative finite fp32 scalar against a binary64 reference."""
    assert_equal(len(actual_bits), 1)
    var actual = actual_bits[0]
    var expected_bits = UInt64(
        bitcast[DType.uint32](Float32(expected_binary64))
    )
    assert_equal(actual < UInt64(0x7F800000), True)
    assert_equal(expected_bits < UInt64(0x7F800000), True)
    var difference = (
        actual - expected_bits if actual
        >= expected_bits else expected_bits - actual
    )
    assert_equal(difference <= max_ulp, True)
