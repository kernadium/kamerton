//! Shared exact binary32 arithmetic for frozen PRNG-001 parameter scales.

use core::cmp::Ordering;

use super::RandomInputError;

const MINIMUM_RESULT_BITS: u32 = 0x3780_0000;
const ONE_BITS: u32 = 0x3F80_0000;
const SIGNIFICAND_MASK: u32 = 0x007F_FFFF;
const IMPLICIT_SIGNIFICAND_BIT: u32 = 0x0080_0000;
const BINARY32_SIGNIFICAND_BITS: u32 = 24;
const BINARY32_DYADIC_BIAS: i32 = 150;

/// Computes the correctly rounded binary32 reciprocal square root of a positive integer.
///
/// # Errors
///
/// Returns [`RandomInputError::ParameterScaleInputNotPositive`] when `positive_integer` is not
/// strictly positive.
pub fn inverse_square_root(positive_integer: i32) -> Result<f32, RandomInputError> {
    let positive_integer = u32::try_from(positive_integer)
        .ok()
        .filter(|value| *value != 0)
        .ok_or(RandomInputError::ParameterScaleInputNotPositive)?;
    let lower_bits = find_lower_neighbor(positive_integer);
    if lower_bits == ONE_BITS {
        return Ok(1.0);
    }

    let upper_bits = lower_bits + 1;
    let rounded_bits =
        match compare_inverse_square_root_to_midpoint(positive_integer, lower_bits, upper_bits) {
            Ordering::Less => lower_bits,
            Ordering::Equal if lower_bits & 1 == 0 => lower_bits,
            Ordering::Greater | Ordering::Equal => upper_bits,
        };
    Ok(f32::from_bits(rounded_bits))
}

/// Multiplies two positive normal binary32 scale values with exact RNE significand arithmetic.
///
/// # Errors
///
/// Returns [`RandomInputError`] when either factor or the rounded product is outside the positive
/// normal binary32 domain.
pub fn multiply_positive_normal(left: f32, right: f32) -> Result<f32, RandomInputError> {
    let left_bits = require_positive_normal(left)?;
    let right_bits = require_positive_normal(right)?;
    let exact_product = u64::from(significand(left_bits)) * u64::from(significand(right_bits));
    let highest_bit_index = exact_product.ilog2();
    let rounding_shift = highest_bit_index - (BINARY32_SIGNIFICAND_BITS - 1);
    let mut rounded_significand = round_right_to_nearest_even(exact_product, rounding_shift);
    let rounding_exponent = i32::try_from(rounding_shift)
        .map_err(|_| RandomInputError::ParameterScaleProductOutOfRange)?;
    let mut dyadic_exponent =
        exponent(left_bits) + exponent(right_bits) - (2 * BINARY32_DYADIC_BIAS) + rounding_exponent;

    if rounded_significand == 1_u64 << BINARY32_SIGNIFICAND_BITS {
        rounded_significand >>= 1;
        dyadic_exponent += 1;
    }

    let result_exponent = dyadic_exponent + BINARY32_DYADIC_BIAS;
    if !(1..255).contains(&result_exponent) {
        return Err(RandomInputError::ParameterScaleProductOutOfRange);
    }
    let result_exponent = u32::try_from(result_exponent)
        .map_err(|_| RandomInputError::ParameterScaleProductOutOfRange)?;
    let result_bits = (result_exponent << 23)
        | (u32::try_from(rounded_significand)
            .map_err(|_| RandomInputError::ParameterScaleProductOutOfRange)?
            & SIGNIFICAND_MASK);
    Ok(f32::from_bits(result_bits))
}

fn find_lower_neighbor(positive_integer: u32) -> u32 {
    let mut lower = MINIMUM_RESULT_BITS;
    let mut upper = ONE_BITS;
    while lower < upper {
        let midpoint = lower + ((upper - lower + 1) >> 1);
        if is_at_or_below_inverse_square_root(positive_integer, midpoint) {
            lower = midpoint;
        } else {
            upper = midpoint - 1;
        }
    }
    lower
}

fn is_at_or_below_inverse_square_root(positive_integer: u32, value_bits: u32) -> bool {
    let significand = u128::from(significand(value_bits));
    let scaled_square = u128::from(positive_integer) * significand * significand;
    let dyadic_exponent = exponent(value_bits) - BINARY32_DYADIC_BIAS;
    let unit = 1_u128 << (dyadic_exponent.unsigned_abs() * 2);
    scaled_square <= unit
}

fn compare_inverse_square_root_to_midpoint(
    positive_integer: u32,
    lower_bits: u32,
    upper_bits: u32,
) -> Ordering {
    let lower_exponent = exponent(lower_bits) - BINARY32_DYADIC_BIAS;
    let upper_exponent = exponent(upper_bits) - BINARY32_DYADIC_BIAS;
    let common_exponent = lower_exponent.min(upper_exponent);
    let lower_significand =
        u128::from(significand(lower_bits)) << (lower_exponent - common_exponent).unsigned_abs();
    let upper_significand =
        u128::from(significand(upper_bits)) << (upper_exponent - common_exponent).unsigned_abs();
    let midpoint_significand = lower_significand + upper_significand;
    let midpoint_exponent = common_exponent - 1;
    let scaled_midpoint_square =
        u128::from(positive_integer) * midpoint_significand * midpoint_significand;
    let unit = 1_u128 << (midpoint_exponent.unsigned_abs() * 2);

    // If n*midpoint^2 is above one, 1/sqrt(n) is below the midpoint.
    unit.cmp(&scaled_midpoint_square)
}

const fn round_right_to_nearest_even(value: u64, shift: u32) -> u64 {
    let retained = value >> shift;
    let remainder_mask = (1_u64 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u64 << (shift - 1);
    if remainder > halfway || (remainder == halfway && retained & 1 != 0) {
        retained + 1
    } else {
        retained
    }
}

fn require_positive_normal(value: f32) -> Result<u32, RandomInputError> {
    let bits = value.to_bits();
    let exponent = exponent(bits);
    if bits & 0x8000_0000 == 0 && (1..255).contains(&exponent) {
        Ok(bits)
    } else {
        Err(RandomInputError::ParameterScaleFactorNotPositiveNormal)
    }
}

fn exponent(bits: u32) -> i32 {
    i32::from(((bits >> 23) & 0xFF).to_le_bytes()[0])
}

const fn significand(bits: u32) -> u32 {
    IMPLICIT_SIGNIFICAND_BIT | (bits & SIGNIFICAND_MASK)
}

#[cfg(test)]
mod when_a_parameter_initialization_scale_primitive_is_evaluated {
    use rstest::rstest;

    use super::{RandomInputError, inverse_square_root, multiply_positive_normal};

    #[rstest]
    #[case::one(1, 0x3F80_0000)]
    #[case::irrational_two(2, 0x3F35_04F3)]
    #[case::irrational_three(3, 0x3F13_CD3A)]
    #[case::irrational_seven(7, 0x3EC1_848F)]
    #[case::power_of_two_odd_exponent(512, 0x3D35_04F3)]
    #[case::maximum_block_count(100_000_000, 0x38D1_B717)]
    #[case::maximum_signed_integer(i32::MAX, 0x37B5_04F3)]
    fn should_round_to_nearest_even_when_inverse_square_root_is_evaluated(
        #[case] positive_integer: i32,
        #[case] expected_bits: u32,
    ) {
        // Given: a positive integer and its retained correctly rounded encoding.

        // When: its reciprocal square root is evaluated with integer arithmetic.
        let observed = inverse_square_root(positive_integer);

        // Then: the binary32 result matches the frozen bit pattern.
        assert_eq!(observed.map(f32::to_bits), Ok(expected_bits));
    }

    #[rstest]
    #[case::zero(0)]
    #[case::negative(-1)]
    #[case::minimum_signed_integer(i32::MIN)]
    fn should_refuse_when_inverse_square_root_input_is_not_positive(#[case] value: i32) {
        // Given: an integer outside the strictly positive scale domain.

        // When: reciprocal-square-root evaluation validates it.
        let observed = inverse_square_root(value);

        // Then: the exact typed refusal is returned.
        assert_eq!(
            observed,
            Err(RandomInputError::ParameterScaleInputNotPositive)
        );
    }

    #[rstest]
    #[case::fixture_round_down(0x3D35_04F3, 0x3EB5_04F3, 0x3C7F_FFFF)]
    #[case::exact_half(0x3CB5_04F3, 0x3F00_0000, 0x3C35_04F3)]
    #[case::integer_domain_floor(0x37B5_04F3, 0x37B5_04F3, 0x2FFF_FFFF)]
    #[case::depth_round_up(0x3F35_04F3, 0x3EE4_F92E, 0x3EA1_E89B)]
    #[case::midpoint_retained_even(0x3F80_0002, 0x3FA0_0000, 0x3FA0_0002)]
    #[case::midpoint_retained_odd(0x3F80_0001, 0x3FC0_0000, 0x3FC0_0002)]
    fn should_round_to_nearest_even_when_positive_normal_scales_are_multiplied(
        #[case] left_bits: u32,
        #[case] right_bits: u32,
        #[case] expected_bits: u32,
    ) {
        // Given: two positive normal scale factors reconstructed from retained bits.

        // When: exact significand arithmetic multiplies and rounds them once.
        let observed =
            multiply_positive_normal(f32::from_bits(left_bits), f32::from_bits(right_bits));

        // Then: the binary32 product matches the frozen bit pattern.
        assert_eq!(observed.map(f32::to_bits), Ok(expected_bits));
    }

    #[rstest]
    #[case::positive_zero(0x0000_0000)]
    #[case::negative_zero(0x8000_0000)]
    #[case::positive_subnormal(0x0000_0001)]
    #[case::negative_one(0xBF80_0000)]
    #[case::positive_infinity(0x7F80_0000)]
    #[case::not_a_number(0x7FC0_0001)]
    fn should_refuse_when_scale_factor_is_outside_positive_normal_domain(
        #[case] invalid_bits: u32,
    ) {
        // Given: one value outside the positive normal binary32 domain.
        let invalid = f32::from_bits(invalid_bits);

        // When: either multiplication operand receives the invalid factor.
        let invalid_left = multiply_positive_normal(invalid, 1.0);
        let invalid_right = multiply_positive_normal(1.0, invalid);

        // Then: both positions return the same typed refusal.
        assert_eq!(
            (invalid_left, invalid_right),
            (
                Err(RandomInputError::ParameterScaleFactorNotPositiveNormal),
                Err(RandomInputError::ParameterScaleFactorNotPositiveNormal),
            )
        );
    }

    #[rstest]
    #[case::underflow(0x0080_0000, 0x0080_0000)]
    #[case::overflow(0x7F7F_FFFF, 0x7F7F_FFFF)]
    fn should_refuse_when_scale_product_is_outside_positive_normal_domain(
        #[case] left_bits: u32,
        #[case] right_bits: u32,
    ) {
        // Given: two positive normal factors whose exact product leaves that domain.

        // When: checked scale multiplication rounds the product.
        let observed =
            multiply_positive_normal(f32::from_bits(left_bits), f32::from_bits(right_bits));

        // Then: the product is refused instead of silently underflowing or overflowing.
        assert_eq!(
            observed,
            Err(RandomInputError::ParameterScaleProductOutOfRange)
        );
    }
}
