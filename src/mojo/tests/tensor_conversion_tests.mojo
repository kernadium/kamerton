"""Runtime BDD tests for fresh rank-generic tensor conversion."""

from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import (
    canonical_row_major_strides,
    convert_scalar,
    convert_tensor,
    DataTypeError,
    ElementDataType,
    identity_layout_transform,
    NormalizedLayoutTransform,
    TensorConversionResult,
    TensorView,
    TensorViewClass,
)
from tests.tensor_view_support import (
    _assert_bits,
    _data_type,
    _shape,
    _transform,
    _view_with_steps,
)


def _view(
    var storage_bits: List[UInt64],
    dimensions: List[UInt64],
    strides: List[UInt64],
    storage_offset: UInt64,
    axes: List[UInt8],
    steps: List[UInt64],
    element_data_type: ElementDataType,
) raises -> TensorView:
    return _view_with_steps(
        storage_bits^,
        dimensions,
        strides,
        storage_offset,
        axes,
        axes,
        steps,
        element_data_type,
    )


def _address(
    logical_index: UInt64,
    dimensions: List[UInt64],
    strides: List[UInt64],
    storage_offset: UInt64,
) -> Int:
    var remainder = logical_index
    var address = storage_offset
    for axis in range(len(dimensions) - 1, -1, -1):
        var coordinate = remainder % dimensions[axis]
        remainder //= dimensions[axis]
        address += coordinate * strides[axis]
    return Int(address)


def _element_count(dimensions: List[UInt64]) -> UInt64:
    var result = UInt64(1)
    for dimension in dimensions:
        result *= dimension
    return result


@fieldwise_init
struct _ConversionViewDescriptor(Movable):
    var dimensions: List[UInt64]
    var strides: List[UInt64]
    var axes: List[UInt8]
    var steps: List[UInt64]
    var storage_offset: UInt64


def _conversion_view_descriptor(view_case: Int) -> _ConversionViewDescriptor:
    var dimensions = List[UInt64]()
    var strides = List[UInt64]()
    var axes = List[UInt8]()
    var steps = List[UInt64]()
    var storage_offset = UInt64(0)
    if view_case == 1:
        dimensions = [UInt64(2), UInt64(3)]
        strides = [UInt64(1), UInt64(2)]
        axes = [UInt8(1), UInt8(0)]
        steps = [UInt64(1), UInt64(1)]
    elif view_case == 2:
        dimensions = [UInt64(3)]
        strides = [UInt64(1)]
        axes = [UInt8(0)]
        steps = [UInt64(1)]
        storage_offset = 1
    elif view_case == 3:
        dimensions = [
            UInt64(1),
            UInt64(1),
            UInt64(1),
            UInt64(1),
            UInt64(1),
            UInt64(1),
            UInt64(1),
            UInt64(2),
        ]
        strides = [
            UInt64(4),
            UInt64(4),
            UInt64(4),
            UInt64(4),
            UInt64(4),
            UInt64(4),
            UInt64(4),
            UInt64(2),
        ]
        axes = [
            UInt8(0),
            UInt8(1),
            UInt8(2),
            UInt8(3),
            UInt8(4),
            UInt8(5),
            UInt8(6),
            UInt8(7),
        ]
        steps = [
            UInt64(2),
            UInt64(2),
            UInt64(2),
            UInt64(2),
            UInt64(2),
            UInt64(2),
            UInt64(2),
            UInt64(2),
        ]
    return _ConversionViewDescriptor(
        dimensions^, strides^, axes^, steps^, storage_offset
    )


def _source_view(view_case: Int) raises -> TensorView:
    var descriptor = _conversion_view_descriptor(view_case)
    var element_count = _element_count(descriptor.dimensions)
    var maximum_address = descriptor.storage_offset
    for axis in range(len(descriptor.dimensions)):
        maximum_address += (
            descriptor.dimensions[axis] - 1
        ) * descriptor.strides[axis]
    var storage = List[UInt64](capacity=Int(maximum_address + 1))
    for _ in range(Int(maximum_address + 1)):
        storage.append(UInt64(0x7FF8000000000001))
    for logical_index in range(Int(element_count)):
        storage[
            _address(
                UInt64(logical_index),
                descriptor.dimensions,
                descriptor.strides,
                descriptor.storage_offset,
            )
        ] = bitcast[DType.uint64](Float64(logical_index + 1))
    return _view(
        storage^,
        descriptor.dimensions,
        descriptor.strides,
        descriptor.storage_offset,
        descriptor.axes,
        descriptor.steps,
        _data_type("fp64"),
    )


def _contiguous_source(
    var source_bits: List[UInt64], element_data_type: ElementDataType
) raises -> TensorView:
    var dimensions: List[UInt64] = [UInt64(len(source_bits))]
    var shape = _shape(dimensions)
    var strides: List[UInt64]
    var transform: NormalizedLayoutTransform
    try:
        strides = canonical_row_major_strides(shape.dimensions())
        transform = identity_layout_transform(1)
    except error:
        raise Error(
            "unexpected_contiguous_descriptor_refusal:" + error.identifier()
        )
    return _view(
        source_bits^,
        dimensions,
        strides,
        0,
        [UInt8(0)],
        transform.steps(),
        element_data_type,
    )


def _convert(
    source: TensorView, destination_data_type: ElementDataType
) raises -> TensorConversionResult:
    try:
        return convert_tensor(source, destination_data_type)
    except error:
        raise Error(
            "unexpected_tensor_conversion_refusal:" + error.identifier()
        )


def test_should_return_fresh_direct_result_when_view_class_and_rank_are_accepted() raises:
    # Given: All four LAYOUT-001 view classes at ranks zero, two, one, and eight.
    var expected_classes: List[String] = [
        "contiguous_zero_offset_row_major",
        "transposed_or_permuted_zero_offset",
        "offset_contiguous",
        "strided_noncontiguous",
    ]
    var destination_identifiers: List[String] = ["fp32", "bf16"]
    var fp64 = _data_type("fp64")
    # When: Each borrowed logical view is converted through both direct routes.
    var exercised = 0
    for view_case in range(len(expected_classes)):
        for destination_identifier in destination_identifiers:
            var source = _source_view(view_case)
            var source_before = source.storage_bits()
            var destination_data_type = _data_type(destination_identifier)
            var result = _convert(source, destination_data_type)
            var repeated_result = _convert(source, destination_data_type)
            var expected = List[UInt64](capacity=Int(source.element_count()))
            for logical_index in range(Int(source.element_count())):
                try:
                    expected.append(
                        convert_scalar(
                            source.logical_bits(UInt64(logical_index)),
                            fp64,
                            destination_data_type,
                        )
                    )
                except error:
                    raise Error(
                        "unexpected_scalar_refusal:" + error.identifier()
                    )
            # Then: The output is fresh, contiguous, exact, and materialization-free.
            assert_equal(
                source.view_class().identifier(), expected_classes[view_case]
            )
            assert_equal(
                result.destination_view_class().identifier(),
                "contiguous_zero_offset_row_major",
            )
            assert_equal(
                result.destination_data_type().identifier(),
                destination_identifier,
            )
            assert_equal(result.materialization_count(), UInt64(0))
            _assert_bits(
                result.destination_shape_dimensions(),
                source.shape_dimensions(),
            )
            assert_equal(
                result.destination_storage_identity()
                != source.storage_identity(),
                True,
            )
            assert_equal(
                result.destination_storage_identity()
                != repeated_result.destination_storage_identity(),
                True,
            )
            _assert_bits(result.destination_storage_bits(), expected)
            _assert_bits(source.storage_bits(), source_before)
            exercised += 1
    assert_equal(exercised, 8)


def test_should_match_exact_bits_when_direct_rne_known_answers_are_converted() raises:
    # Given: Midpoint-adjacent retained scalar-KAT rows grouped into tensors.
    var binary32_source: List[UInt64] = [
        UInt64(0x3FF000000FFFFFFF),
        UInt64(0x3FF0000010000000),
        UInt64(0x3FF0000010000001),
        UInt64(0x3FF0000030000000),
    ]
    var bfloat16_source: List[UInt64] = [
        UInt64(0x3FF00FFFFFFFFFFF),
        UInt64(0x3FF0100000000000),
        UInt64(0x3FF0100000000001),
        UInt64(0x3FF0300000000000),
    ]
    # When: Both rank-one tensors execute their disclosed direct routes.
    var binary32_result = _convert(
        _contiguous_source(binary32_source^, _data_type("fp64")),
        _data_type("fp32"),
    )
    var bfloat16_result = _convert(
        _contiguous_source(bfloat16_source^, _data_type("fp64")),
        _data_type("bf16"),
    )
    # Then: Exact destination payloads and route identities match the asset rows.
    _assert_bits(
        binary32_result.destination_storage_bits(),
        [
            UInt64(0x3F800000),
            UInt64(0x3F800000),
            UInt64(0x3F800001),
            UInt64(0x3F800002),
        ],
    )
    _assert_bits(
        bfloat16_result.destination_storage_bits(),
        [
            UInt64(0x3F80),
            UInt64(0x3F80),
            UInt64(0x3F81),
            UInt64(0x3F82),
        ],
    )
    assert_equal(binary32_result.executed_route(), "fp64_to_fp32_direct_rne_v1")
    assert_equal(bfloat16_result.executed_route(), "fp64_to_bf16_direct_rne_v1")


def test_should_publish_no_result_when_late_element_is_nonfinite_or_overflows() raises:
    # Given: Four tensors whose final element fails after two finite elements.
    var late_bits: List[UInt64] = [
        UInt64(0x7FF8000000000001),
        UInt64(0x7FF0000000000000),
        UInt64(0x47EFFFFFF0000000),
        UInt64(0x47EFF00000000000),
    ]
    var destinations: List[String] = ["fp32", "bf16", "fp32", "bf16"]
    # When: Each conversion reaches the late finite-value boundary.
    var refusal_count = 0
    for case_index in range(len(late_bits)):
        var source = _contiguous_source(
            [
                UInt64(0x3FF0000000000000),
                UInt64(0x4000000000000000),
                late_bits[case_index],
            ],
            _data_type("fp64"),
        )
        var destination_data_type = _data_type(destinations[case_index])
        var before = source.storage_bits()
        try:
            _ = convert_tensor(source, destination_data_type)
        except error:
            if error != DataTypeError.non_finite_value:
                raise Error("late_refusal:wrong_error:" + error.identifier())
            refusal_count += 1
        _assert_bits(source.storage_bits(), before)
    # Then: Every case refuses atomically and preserves the complete source.
    assert_equal(refusal_count, len(late_bits))


def test_should_refuse_conversion_when_source_or_destination_dtype_is_unsupported() raises:
    # Given: A binary32 source and an unsupported fp64 destination request.
    var wrong_source = _contiguous_source(
        [UInt64(0x3F800000)], _data_type("fp32")
    )
    var fp64_source = _contiguous_source(
        [UInt64(0x3FF0000000000000)], _data_type("fp64")
    )
    var fp32 = _data_type("fp32")
    var fp64 = _data_type("fp64")
    # When: Both unregistered tensor routes reach the facade.
    var source_refused = False
    var destination_refused = False
    try:
        _ = convert_tensor(wrong_source, fp32)
    except error:
        source_refused = error == DataTypeError.unsupported_source_dtype
    try:
        _ = convert_tensor(fp64_source, fp64)
    except error:
        destination_refused = (
            error == DataTypeError.unsupported_destination_dtype
        )
    # Then: Source and destination mismatches retain distinct typed identities.
    assert_equal(source_refused, True)
    assert_equal(destination_refused, True)


def test_should_refuse_view_when_logical_addresses_overlap() raises:
    # Given: A rank-two descriptor whose two logical axes share one stride.
    var shape = _shape([UInt64(2), UInt64(2)])
    var transform = _transform([UInt8(0), UInt8(1)], [UInt64(1), UInt64(1)])
    var fp64 = _data_type("fp64")
    # When: The conservative LAYOUT-001 nonoverlap proof authenticates it.
    var refused = False
    try:
        _ = TensorView(
            [UInt64(0), UInt64(0), UInt64(0)],
            shape.dimensions(),
            [UInt64(1), UInt64(1)],
            0,
            3,
            [UInt8(0), UInt8(1)],
            transform,
            fp64,
        )
    except error:
        refused = error == DataTypeError.unsupported_view
    # Then: The overlapping view is refused before any conversion can begin.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
