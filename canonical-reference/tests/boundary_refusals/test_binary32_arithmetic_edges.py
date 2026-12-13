"""Binary32 arithmetic leaves: fused operand admission, large exponents and the square root."""

from __future__ import annotations

import numpy as np
import pytest

from kamerton_canonical.data_type.binary32 import (
    BINARY32_FORMAT,
    BINARY64_FORMAT,
    IeeeFloatFormat,
    context,
    floor_log2_ratio,
    fused_multiply_add_binary32_bits,
    mpf_to_ieee_bits,
    round_ratio_to_ieee_bits,
    round_scaled_ratio_to_even,
    stable_operation_bits,
)

_ONE = 0x3F80_0000
_POSITIVE_INFINITY = 0x7F80_0000
_QUIET_NAN = 0x7FC0_0000
_FORMATS = (BINARY32_FORMAT, BINARY64_FORMAT)


def _bits(value: float) -> int:
    return int(np.float32(value).view(np.uint32))


@pytest.mark.parametrize(
    ("operands", "message"),
    [
        pytest.param((True, _ONE, _ONE), "unsigned 32-bit words", id="boolean-left-operand"),
        pytest.param((_ONE, -1, _ONE), "unsigned 32-bit words", id="negative-right-operand"),
        pytest.param((_ONE, _ONE, 1 << 32), "unsigned 32-bit words", id="wide-addend"),
        pytest.param((_POSITIVE_INFINITY, _ONE, _ONE), "must be finite", id="infinite-left"),
        pytest.param((_ONE, _ONE, _QUIET_NAN), "must be finite", id="nan-addend"),
    ],
)
def test_should_refuse_fused_operands_when_a_word_is_not_a_finite_binary32_value(
    operands: tuple[int, int, int], message: str
) -> None:
    # Given: three fused operands with one non-word or non-finite binary32 value.
    # When: the exact product-plus-addend is requested.
    # Then: the operand is refused before any arithmetic is performed.
    with pytest.raises(ValueError, match=message):
        fused_multiply_add_binary32_bits(*operands)


def test_should_round_a_fused_result_once_when_every_operand_exponent_is_nonnegative() -> None:
    # Given: operands of 2^24, whose integer significands all carry nonnegative exponents.
    large = _bits(2.0**24)
    # When: 2^24 * 2^24 + 2^24 is formed exactly and rounded once to binary32.
    result = fused_multiply_add_binary32_bits(large, large, large)
    # Then: the exact tie 2^48 + 2^24 rounds to even, which a binary64 sum confirms here.
    assert result == _bits(2.0**48 + 2.0**24) == _bits(2.0**48)


def test_should_return_the_exact_root_when_a_perfect_square_is_evaluated() -> None:
    # Given: the binary32 word of four.
    four = _bits(4.0)
    # When: the stable square root is evaluated at both witness precisions.
    root = stable_operation_bits("square_root", (four,))
    # Then: the agreed binary32 result is exactly two.
    assert root == _bits(2.0)


@pytest.mark.parametrize("float_format", _FORMATS, ids=("binary32", "binary64"))
@pytest.mark.parametrize(
    "sentinel", ("inf", "-inf", "nan"), ids=("positive-infinity", "negative-infinity", "nan")
)
def test_should_refuse_nonfinite_mpf_when_converting_to_ieee_bits(
    float_format: IeeeFloatFormat, sentinel: str
) -> None:
    # Given: a pinned mpmath sentinel (+infinity, -infinity, or NaN).
    value = context(256).mpf(sentinel)
    # When: the finite-only IEEE bit converter is called for binary32 or binary64.
    # Then: the sentinel is refused instead of turning into positive zero.
    with pytest.raises(ValueError, match="finite mpmath value"):
        mpf_to_ieee_bits(value, float_format)


@pytest.mark.parametrize("float_format", _FORMATS, ids=("binary32", "binary64"))
@pytest.mark.parametrize("numerator", (0, 1, -1), ids=("zero-over-zero", "pos-over-zero", "neg"))
def test_should_refuse_zero_denominator_when_rounding_rational_to_ieee_bits(
    float_format: IeeeFloatFormat, numerator: int
) -> None:
    # Given: an undefined rational with zero denominator (including 0/0).
    # When: the rational-to-IEEE converter is called for binary32 or binary64.
    # Then: the zero denominator is refused before zero-numerator short-circuiting.
    with pytest.raises(ValueError, match="nonzero denominator"):
        round_ratio_to_ieee_bits(numerator, 0, float_format)


def test_should_refuse_nonpositive_domain_when_low_level_ratio_helpers_are_called() -> None:
    # Given: zero and negative operands for the low-level unsigned/positive ratio helpers.
    # When: floor_log2_ratio and round_scaled_ratio_to_even receive invalid operands.
    # Then: both refuse explicitly with ValueError.
    with pytest.raises(ValueError, match="positive integer"):
        floor_log2_ratio(0, 1)
    with pytest.raises(ValueError, match="positive integer"):
        floor_log2_ratio(1, 0)
    with pytest.raises(ValueError, match="positive integer"):
        floor_log2_ratio(1, -1)
    with pytest.raises(ValueError, match="positive denominator"):
        round_scaled_ratio_to_even(1, 0, 0)
    with pytest.raises(ValueError, match="positive denominator"):
        round_scaled_ratio_to_even(1, -1, 0)
    with pytest.raises(ValueError, match="nonnegative numerator"):
        round_scaled_ratio_to_even(-1, 1, 0)


@pytest.mark.parametrize("float_format", _FORMATS, ids=("binary32", "binary64"))
def test_should_preserve_zero_subnormal_and_finite_overflow_when_rounding_ieee_bits(
    float_format: IeeeFloatFormat,
) -> None:
    # Given: exact finite zero, negative zero, signed rational, subnormal, and overflow values.
    mp = context(256)
    smallest_subnormal_denominator = 1 << float_format.subnormal_scale_power
    overflow_numerator = 1 << (float_format.maximum_normal_exponent + 1)
    neg_one_bits = float_format.sign_bit | (
        float_format.exponent_bias << float_format.fraction_bits
    )

    # When: both rational and mpmath finite converters round those boundary values.
    pos_zero_rat = round_ratio_to_ieee_bits(0, 1, float_format)
    neg_zero_rat = round_ratio_to_ieee_bits(0, 1, float_format, negative_zero=True)
    neg_denom_rat = round_ratio_to_ieee_bits(1, -1, float_format)
    pos_zero_mpf = mpf_to_ieee_bits(mp.mpf("0"), float_format)
    subnormal_rat = round_ratio_to_ieee_bits(1, smallest_subnormal_denominator, float_format)
    subnormal_mpf = mpf_to_ieee_bits(
        mp.fdiv(mp.mpf(1), mp.mpf(smallest_subnormal_denominator)), float_format
    )
    overflow_pos_rat = round_ratio_to_ieee_bits(overflow_numerator, 1, float_format)
    overflow_neg_mpf = mpf_to_ieee_bits(mp.mpf(-overflow_numerator), float_format)

    # Then: valid zero signs, negative denominators, subnormals, and overflow stay exact.
    assert pos_zero_rat == 0
    assert neg_zero_rat == float_format.sign_bit
    assert neg_denom_rat == neg_one_bits
    assert pos_zero_mpf == 0
    assert subnormal_rat == 1
    assert subnormal_mpf == 1
    assert overflow_pos_rat == float_format.positive_infinity_bits
    assert overflow_neg_mpf == (float_format.sign_bit | float_format.positive_infinity_bits)
