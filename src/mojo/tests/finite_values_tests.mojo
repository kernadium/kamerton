"""BDD tests for Mojo finite-value validation."""

from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import DataTypeError, validate_finite
from kamerton_mojo.data_type.finite_values import (
    _validate_binary32_bits,
    _validate_bfloat16_bits,
)


def _validate_fp64_admitted(value: Float64) raises:
    try:
        validate_finite(value)
    except error:
        raise Error("unexpected_fp64_finite_refusal:" + error.identifier())


def _validate_fp32_admitted(value: Float32) raises:
    try:
        validate_finite(value)
    except error:
        raise Error("unexpected_fp32_finite_refusal:" + error.identifier())


def _validate_binary32_bits_admitted(value: UInt32) raises:
    try:
        _validate_binary32_bits(value)
    except error:
        raise Error("unexpected_binary32_finite_refusal:" + error.identifier())


def _validate_bfloat16_bits_admitted(value: UInt16) raises:
    try:
        _validate_bfloat16_bits(value)
    except error:
        raise Error("unexpected_bfloat16_finite_refusal:" + error.identifier())


def _assert_non_finite[
    ValueType: Copyable,
    validate: def(ValueType) thin raises DataTypeError -> None,
](case_id: String, value: ValueType) raises:
    var refused = False
    try:
        validate(value)
    except error:
        refused = True
        if error != DataTypeError.non_finite_value:
            raise Error(case_id + ":wrong_error:" + error.identifier())
    if not refused:
        raise Error(case_id + ":value_was_admitted")


def _assert_fp64_non_finite(case_id: String, value: Float64) raises:
    _assert_non_finite[Float64, validate_finite](case_id, value)


def _assert_fp32_non_finite(case_id: String, value: Float32) raises:
    _assert_non_finite[Float32, validate_finite](case_id, value)


def _assert_binary32_bits_non_finite(case_id: String, value: UInt32) raises:
    _assert_non_finite[UInt32, _validate_binary32_bits](case_id, value)


def _assert_bfloat16_bits_non_finite(case_id: String, value: UInt16) raises:
    _assert_non_finite[UInt16, _validate_bfloat16_bits](case_id, value)


def test_should_preserve_bits_when_floating_representation_is_finite() raises:
    # Given: Finite subnormals and signed zero in every admitted representation.
    var binary64_subnormal_bits = UInt64(0x0000000000000001)
    var binary64_subnormal = bitcast[DType.float64](binary64_subnormal_bits)
    var binary32_subnormal_bits = UInt32(0x00000001)
    var binary32_subnormal = bitcast[DType.float32](binary32_subnormal_bits)
    var binary32_negative_zero_bits = UInt32(0x80000000)
    var bfloat16_subnormal_bits = UInt16(0x0001)

    # When: Finite validation examines each scalar or exact stored payload.
    _validate_fp64_admitted(binary64_subnormal)
    _validate_fp32_admitted(binary32_subnormal)
    _validate_binary32_bits_admitted(binary32_negative_zero_bits)
    _validate_bfloat16_bits_admitted(bfloat16_subnormal_bits)

    # Then: Validation succeeds without changing any payload bit.
    assert_equal(
        bitcast[DType.uint64](binary64_subnormal), binary64_subnormal_bits
    )
    assert_equal(
        bitcast[DType.uint32](binary32_subnormal), binary32_subnormal_bits
    )
    assert_equal(binary32_negative_zero_bits, UInt32(0x80000000))
    assert_equal(bfloat16_subnormal_bits, UInt16(0x0001))


def test_should_fail_atomically_when_binary64_representation_is_nonfinite() raises:
    # Given: Exact binary64 NaN and positive/negative infinity payloads.
    var nan_bits = UInt64(0x7FF8000000000001)
    var positive_infinity_bits = UInt64(0x7FF0000000000000)
    var negative_infinity_bits = UInt64(0xFFF0000000000000)
    var nan = bitcast[DType.float64](nan_bits)
    var positive_infinity = bitcast[DType.float64](positive_infinity_bits)
    var negative_infinity = bitcast[DType.float64](negative_infinity_bits)

    # When: Each exact non-finite value is selected for finite validation.

    # Then: Every value is refused without changing its bits.
    _assert_fp64_non_finite("FINITE_FP64_NAN", nan)
    _assert_fp64_non_finite("FINITE_FP64_POSITIVE_INFINITY", positive_infinity)
    _assert_fp64_non_finite("FINITE_FP64_NEGATIVE_INFINITY", negative_infinity)
    assert_equal(bitcast[DType.uint64](nan), nan_bits)
    assert_equal(
        bitcast[DType.uint64](positive_infinity), positive_infinity_bits
    )
    assert_equal(
        bitcast[DType.uint64](negative_infinity), negative_infinity_bits
    )


def test_should_fail_atomically_when_binary32_representation_is_nonfinite() raises:
    # Given: Exact binary32 NaN and positive/negative infinity payloads.
    var nan_bits = UInt32(0x7FC00001)
    var positive_infinity_bits = UInt32(0x7F800000)
    var negative_infinity_bits = UInt32(0xFF800000)
    var nan = bitcast[DType.float32](nan_bits)
    var positive_infinity = bitcast[DType.float32](positive_infinity_bits)
    var negative_infinity = bitcast[DType.float32](negative_infinity_bits)

    # When: Value and raw-bit routes select the exact non-finite payloads.

    # Then: Every route refuses without changing a payload bit.
    _assert_fp32_non_finite("FINITE_FP32_NAN", nan)
    _assert_fp32_non_finite("FINITE_FP32_POSITIVE_INFINITY", positive_infinity)
    _assert_fp32_non_finite("FINITE_FP32_NEGATIVE_INFINITY", negative_infinity)
    _assert_binary32_bits_non_finite("FINITE_FP32_BITS_NAN", nan_bits)
    assert_equal(bitcast[DType.uint32](nan), nan_bits)
    assert_equal(
        bitcast[DType.uint32](positive_infinity), positive_infinity_bits
    )
    assert_equal(
        bitcast[DType.uint32](negative_infinity), negative_infinity_bits
    )


def test_should_fail_atomically_when_bfloat16_representation_is_nonfinite() raises:
    # Given: Exact bfloat16 NaN and positive/negative infinity payloads.
    var nan_bits = UInt16(0x7FC1)
    var positive_infinity_bits = UInt16(0x7F80)
    var negative_infinity_bits = UInt16(0xFF80)

    # When: Raw-payload validation selects each non-finite bfloat16 encoding.

    # Then: Every encoding is refused without widening or mutation.
    _assert_bfloat16_bits_non_finite("FINITE_BF16_NAN", nan_bits)
    _assert_bfloat16_bits_non_finite(
        "FINITE_BF16_POSITIVE_INFINITY", positive_infinity_bits
    )
    _assert_bfloat16_bits_non_finite(
        "FINITE_BF16_NEGATIVE_INFINITY", negative_infinity_bits
    )
    assert_equal(nan_bits, UInt16(0x7FC1))
    assert_equal(positive_infinity_bits, UInt16(0x7F80))
    assert_equal(negative_infinity_bits, UInt16(0xFF80))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
