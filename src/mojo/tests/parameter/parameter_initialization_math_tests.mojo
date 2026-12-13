"""BDD tests for strict PRNG-001 parameter-initialization arithmetic."""

from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.random_number_generation import RandomInputError
from kamerton_mojo.random_number_generation.normal_conversion import (
    _NormalAddress,
    _indexed_normal,
    _normal_address,
)
from kamerton_mojo.random_number_generation.parameter_scale import (
    _inverse_square_root32,
    _multiply_positive_normal32,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)


def _admit_math() raises -> _StrictNormalMath:
    try:
        return _StrictNormalMath()
    except error:
        raise Error("unexpected_strict_math_refusal:" + error.identifier())


def _bits(value: Float32) -> UInt32:
    return bitcast[DType.uint32](value)


def _admit_address(
    matrix: UInt64, element: UInt64, attempt: UInt32
) raises -> _NormalAddress:
    try:
        return _normal_address(matrix, element, attempt)
    except error:
        raise Error("unexpected_normal_address_refusal:" + error.identifier())


def _admit_normal(
    key: UInt64,
    matrix: UInt64,
    element: UInt64,
    normal_math: _StrictNormalMath,
) raises -> Float32:
    try:
        return _indexed_normal(key, matrix, element, normal_math)
    except error:
        raise Error(
            "unexpected_normal_conversion_refusal:" + error.identifier()
        )


def _admit_inverse_square_root(value: Int32) raises -> Float32:
    try:
        return _inverse_square_root32(value)
    except error:
        raise Error(
            "unexpected_inverse_square_root_refusal:" + error.identifier()
        )


def _admit_scale_product(left: Float32, right: Float32) raises -> Float32:
    try:
        return _multiply_positive_normal32(left, right)
    except error:
        raise Error("unexpected_scale_product_refusal:" + error.identifier())


def test_should_admit_provider_when_frozen_scalar_witnesses_pass() raises:
    # Given: the pinned Mojo compiler executing the embedded 25-witness scalar battery.
    # When: The exact production provider is admitted.
    var normal_math = _admit_math()
    # Then: Its identity binds CORE-MATH source, Mojo port, and battery revisions.
    assert_equal(
        normal_math.identity(),
        (
            "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_"
            "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_"
            "mojo_core_math_logf_port_v1_strict_scalar_semantics_battery_v1"
        ),
    )


def test_should_map_exact_address_when_normal_coordinate_is_bounded() raises:
    # Given: Both attempt parities, the next pair, and the terminal coordinate.
    var attempts: List[UInt32] = [0, 1, 2, 255]
    var expected_streams: List[UInt64] = [
        0x1800000000000380,
        0x1800000000000380,
        0x1800000000000381,
        0x18000008F0D180FF,
    ]
    var expected_first_lanes: List[UInt8] = [0, 2, 0, 2]
    # When: Each frozen coordinate is derived independently.
    for index in range(len(attempts)):
        var matrix = UInt64(7) if index < 3 else UInt64(300000001)
        var element = UInt64(11) if index < 3 else UInt64.MAX
        var address = _admit_address(matrix, element, attempts[index])
        # Then: Pair halves select streams and parity selects adjacent lanes.
        assert_equal(address.stream_id, expected_streams[index])
        assert_equal(address.block_counter, element)
        assert_equal(address.first_lane, expected_first_lanes[index])
        assert_equal(address.second_lane, expected_first_lanes[index] + 1)


def test_should_match_retained_bits_when_indexed_normal_is_converted() raises:
    # Given: Four independent coordinates spanning rejection and maximum-address paths.
    var keys: List[UInt64] = [0, 1, 5, UInt64.MAX]
    var matrices: List[UInt64] = [0, 1, 0, 300000001]
    var elements: List[UInt64] = [0, 1, 0, UInt64.MAX]
    var expected: List[UInt32] = [
        0xBE9E2D6B,
        0x3F879096,
        0x400C54F2,
        0xBF038FE7,
    ]
    var normal_math = _admit_math()
    # When: Philox words traverse the bounded polar conversion.
    for index in range(len(keys)):
        var observed = _admit_normal(
            keys[index], matrices[index], elements[index], normal_math
        )
        # Then: The first accepted component has the protected binary32 bits.
        assert_equal(_bits(observed), expected[index])


def test_should_refuse_before_sampling_when_normal_coordinate_is_invalid() raises:
    # Given: The adjacent invalid matrix and attempt coordinates.
    # When: Each crosses the exact address boundary.
    var matrix_error = ""
    var attempt_error = ""
    try:
        _ = _normal_address(300000002, 0, 0)
    except error:
        matrix_error = error.identifier()
    try:
        _ = _normal_address(0, 0, 256)
    except error:
        attempt_error = error.identifier()
    # Then: Neither value aliases a registered tuple.
    assert_equal(
        matrix_error,
        RandomInputError.random_matrix_ordinal_out_of_range.identifier(),
    )
    assert_equal(
        attempt_error,
        RandomInputError.sampler_attempt_out_of_range.identifier(),
    )


def test_should_round_exactly_when_inverse_square_root_is_evaluated() raises:
    # Given: Boundary, irrational, power-of-two, and maximum model dimensions.
    var inputs: List[Int32] = [1, 2, 3, 7, 512, 100000000, Int32.MAX]
    var expected: List[UInt32] = [
        0x3F800000,
        0x3F3504F3,
        0x3F13CD3A,
        0x3EC1848F,
        0x3D3504F3,
        0x38D1B717,
        0x37B504F3,
    ]
    # When: Integer midpoint comparison rounds each reciprocal square root.
    for index in range(len(inputs)):
        # Then: Every direct binary32 result matches its independent oracle row.
        assert_equal(
            _bits(_admit_inverse_square_root(inputs[index])), expected[index]
        )


def test_should_round_exactly_when_positive_scales_are_multiplied() raises:
    # Given: Six significand products covering down/up, ties, and binade carry.
    var left: List[UInt32] = [
        0x3D3504F3,
        0x3CB504F3,
        0x37B504F3,
        0x3F3504F3,
        0x3F800002,
        0x3F800001,
    ]
    var right: List[UInt32] = [
        0x3EB504F3,
        0x3F000000,
        0x37B504F3,
        0x3EE4F92E,
        0x3FA00000,
        0x3FC00000,
    ]
    var expected: List[UInt32] = [
        0x3C7FFFFF,
        0x3C3504F3,
        0x2FFFFFFF,
        0x3EA1E89B,
        0x3FA00002,
        0x3FC00002,
    ]
    # When: Exact significands multiply and round once.
    for index in range(len(left)):
        var observed = _admit_scale_product(
            bitcast[DType.float32](left[index]),
            bitcast[DType.float32](right[index]),
        )
        # Then: Midpoint parity and carry match the retained result.
        assert_equal(_bits(observed), expected[index])


def test_should_refuse_when_parameter_scale_input_is_outside_domain() raises:
    # Given: A nonpositive root input and a nonnormal multiplication factor.
    # When: Each reaches exact parameter-scale admission.
    var root_error = ""
    var factor_error = ""
    try:
        _ = _inverse_square_root32(0)
    except error:
        root_error = error.identifier()
    try:
        _ = _multiply_positive_normal32(bitcast[DType.float32](UInt32(1)), 1)
    except error:
        factor_error = error.identifier()
    # Then: No invalid scale enters engine materialization.
    assert_equal(
        root_error,
        RandomInputError.parameter_scale_input_not_positive.identifier(),
    )
    assert_equal(
        factor_error,
        RandomInputError.parameter_scale_factor_not_positive_normal.identifier(),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
