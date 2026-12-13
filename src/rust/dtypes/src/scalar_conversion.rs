//! Direct binary64-to-binary32 and binary64-to-bfloat16 scalar conversion.

use core::fmt;

const BINARY64_FRACTION_MASK: u64 = (1_u64 << 52) - 1;
const BINARY64_EXPONENT_BIAS: i32 = 1023;
const BINARY64_EXPONENT_MAXIMUM: u64 = 0x7FF;

const BINARY32_FORMAT: DestinationFormat = DestinationFormat {
    sign_shift: 32,
    sign_mask: 0x8000_0000,
    infinity: 0x7F80_0000,
    fraction_mask: 0x007F_FFFF,
    canonical_nan: 0x7FC0_0000,
    exponent_bias: 127,
    minimum_normal_exponent: -126,
    maximum_normal_exponent: 127,
    half_minimum_subnormal_exponent: -150,
    normal_significand_shift: 29,
    subnormal_shift_offset: 97,
    fraction_bit_count: 23,
};

const BFLOAT16_FORMAT: DestinationFormat = DestinationFormat {
    sign_shift: 48,
    sign_mask: 0x8000,
    infinity: 0x7F80,
    fraction_mask: 0x007F,
    canonical_nan: 0x7FC0,
    exponent_bias: 127,
    minimum_normal_exponent: -126,
    maximum_normal_exponent: 127,
    half_minimum_subnormal_exponent: -134,
    normal_significand_shift: 45,
    subnormal_shift_offset: 81,
    fraction_bit_count: 7,
};

#[derive(Clone, Copy)]
struct DestinationFormat {
    sign_shift: u32,
    sign_mask: u64,
    infinity: u64,
    fraction_mask: u64,
    canonical_nan: u64,
    exponent_bias: i32,
    minimum_normal_exponent: i32,
    maximum_normal_exponent: i32,
    half_minimum_subnormal_exponent: i32,
    normal_significand_shift: u32,
    subnormal_shift_offset: i32,
    fraction_bit_count: u32,
}

/// Selects the closed direct binary64-to-binary32 scalar conversion route.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Binary32Bits;

/// Selects the closed direct binary64-to-bfloat16 scalar conversion route.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BFloat16Bits;

/// One closed direct-RNE scalar conversion route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarConversionRoute {
    /// Direct binary64-to-binary32 round-to-nearest, ties-to-even.
    Binary64ToBinary32DirectRneV1,
    /// Direct binary64-to-bfloat16 round-to-nearest, ties-to-even.
    Binary64ToBFloat16DirectRneV1,
}

impl ScalarConversionRoute {
    /// Returns the exact frozen conversion-route identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Binary64ToBinary32DirectRneV1 => "fp64_to_fp32_direct_rne_v1",
            Self::Binary64ToBFloat16DirectRneV1 => "fp64_to_bf16_direct_rne_v1",
        }
    }
}

/// A scalar conversion refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarConversionError {
    /// The binary64 source is a NaN or infinity.
    NonFiniteSource,
    /// The directly rounded destination is an infinity.
    NonFiniteResult,
}

impl fmt::Display for ScalarConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteSource => formatter.write_str("scalar-conversion source must be finite"),
            Self::NonFiniteResult => formatter.write_str("scalar-conversion result must be finite"),
        }
    }
}

impl std::error::Error for ScalarConversionError {}

/// A sealed destination admitted by [`convert_scalar`].
///
/// The only direct routes are binary64-to-binary32 and
/// binary64-to-bfloat16 round-to-nearest, ties-to-even conversions.
pub trait ScalarConversionDestination: private::Sealed {
    /// Exact destination storage bits.
    type Bits: Copy;

    #[doc(hidden)]
    fn round(source: f64) -> Self::Bits;

    #[doc(hidden)]
    fn result_is_finite(result: Self::Bits) -> bool;
}

impl ScalarConversionDestination for Binary32Bits {
    type Bits = u32;

    fn round(source: f64) -> Self::Bits {
        direct_round_binary64_to_binary32_bits(source)
    }

    fn result_is_finite(result: Self::Bits) -> bool {
        result & 0x7F80_0000 != 0x7F80_0000
    }
}

impl ScalarConversionDestination for BFloat16Bits {
    type Bits = u16;

    fn round(source: f64) -> Self::Bits {
        direct_round_binary64_to_bfloat16_bits(source)
    }

    fn result_is_finite(result: Self::Bits) -> bool {
        result & 0x7F80 != 0x7F80
    }
}

/// Converts one finite binary64 scalar through a closed direct-RNE destination route.
///
/// The returned storage bits are fresh scalar values. A non-finite source or a finite source that
/// rounds to destination infinity is rejected without returning result bits.
///
/// # Errors
///
/// Returns [`ScalarConversionError::NonFiniteSource`] for a NaN or infinity source and
/// [`ScalarConversionError::NonFiniteResult`] when direct rounding overflows the destination.
pub fn convert_scalar<Destination: ScalarConversionDestination>(
    source: f64,
    _: Destination,
) -> Result<Destination::Bits, ScalarConversionError> {
    if !source.is_finite() {
        return Err(ScalarConversionError::NonFiniteSource);
    }
    let result = Destination::round(source);
    if !Destination::result_is_finite(result) {
        return Err(ScalarConversionError::NonFiniteResult);
    }
    Ok(result)
}

/// Rounds binary64 directly to binary32 bits with no intermediate floating representation.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the shared format routine proves its binary32 result fits exactly in 32 bits"
)]
pub const fn direct_round_binary64_to_binary32_bits(value: f64) -> u32 {
    round_binary64_bits(value.to_bits(), BINARY32_FORMAT) as u32
}

/// Rounds binary64 directly to bfloat16 bits with no binary32 intermediate.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the shared format routine proves its bfloat16 result fits exactly in 16 bits"
)]
pub const fn direct_round_binary64_to_bfloat16_bits(value: f64) -> u16 {
    round_binary64_bits(value.to_bits(), BFLOAT16_FORMAT) as u16
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the IEEE binary64 exponent mask proves the narrowed exponent fits in i32"
)]
const fn round_binary64_bits(source_bits: u64, format: DestinationFormat) -> u64 {
    let sign = (source_bits >> format.sign_shift) & format.sign_mask;
    let exponent = ((source_bits >> 52) & BINARY64_EXPONENT_MAXIMUM) as i32;
    let fraction = source_bits & BINARY64_FRACTION_MASK;
    if exponent == BINARY64_EXPONENT_MAXIMUM as i32 {
        return sign
            | if fraction == 0 {
                format.infinity
            } else {
                format.canonical_nan
            };
    }
    if exponent == 0 {
        return sign;
    }
    round_finite(sign, exponent - BINARY64_EXPONENT_BIAS, fraction, format)
}

#[expect(
    clippy::cast_sign_loss,
    reason = "the branch bounds prove the stored exponent and subnormal shift are nonnegative"
)]
const fn round_finite(
    sign: u64,
    mut unbiased_exponent: i32,
    fraction: u64,
    format: DestinationFormat,
) -> u64 {
    let significand = (1_u64 << 52) | fraction;
    if unbiased_exponent > format.maximum_normal_exponent {
        return sign | format.infinity;
    }
    if unbiased_exponent < format.minimum_normal_exponent {
        if unbiased_exponent < format.half_minimum_subnormal_exponent {
            return sign;
        }
        let shift = (-unbiased_exponent - format.subnormal_shift_offset) as u32;
        return sign | round_unsigned_right_to_nearest_even(significand, shift);
    }

    let mut rounded_significand =
        round_unsigned_right_to_nearest_even(significand, format.normal_significand_shift);
    let significand_overflow = 1_u64 << (format.fraction_bit_count + 1);
    if rounded_significand == significand_overflow {
        unbiased_exponent += 1;
        rounded_significand = 1_u64 << format.fraction_bit_count;
        if unbiased_exponent > format.maximum_normal_exponent {
            return sign | format.infinity;
        }
    }

    let stored_exponent =
        ((unbiased_exponent + format.exponent_bias) as u64) << format.fraction_bit_count;
    sign | stored_exponent | (rounded_significand & format.fraction_mask)
}

const fn round_unsigned_right_to_nearest_even(value: u64, shift: u32) -> u64 {
    let divisor = 1_u64 << shift;
    let quotient = value / divisor;
    let remainder = value % divisor;
    let halfway = divisor >> 1;
    if remainder > halfway || (remainder == halfway && quotient & 1 != 0) {
        quotient + 1
    } else {
        quotient
    }
}

mod private {
    pub trait Sealed {}

    impl Sealed for super::Binary32Bits {}
    impl Sealed for super::BFloat16Bits {}
}

#[cfg(test)]
mod when_scalar_conversion_executes {
    use super::{
        BFloat16Bits, Binary32Bits, ScalarConversionError, convert_scalar,
        direct_round_binary64_to_bfloat16_bits, direct_round_binary64_to_binary32_bits,
    };

    #[test]
    fn should_match_direct_routes_when_finite_midpoint_witnesses_are_converted() {
        // Given: exact finite witnesses for binary32 ties-to-even and direct bfloat16 rounding.
        let binary32_source = f64::from_bits(0x3FF0_0000_1000_0000);
        let bfloat16_source = f64::from_bits(0x3FF0_1000_0800_0000);

        // When: both closed scalar conversion routes convert their source directly.
        let binary32 = convert_scalar(binary32_source, Binary32Bits);
        let bfloat16 = convert_scalar(bfloat16_source, BFloat16Bits);

        // Then: exact destination bits preserve ties-to-even and avoid a binary32 intermediate.
        assert_eq!(binary32, Ok(0x3F80_0000));
        assert_eq!(bfloat16, Ok(0x3F81));
        let intermediate_bits = direct_round_binary64_to_binary32_bits(bfloat16_source);
        assert_ne!(
            bfloat16,
            Ok(direct_round_binary64_to_bfloat16_bits(f64::from(
                f32::from_bits(intermediate_bits)
            )))
        );
    }

    #[test]
    fn should_refuse_before_rounding_when_source_is_nonfinite() {
        // Given: one non-finite binary64 source.
        let source = f64::from_bits(0x7FF8_0000_0000_0001);

        // When: scalar conversion is attempted through both closed routes.
        let binary32 = convert_scalar(source, Binary32Bits);
        let bfloat16 = convert_scalar(source, BFloat16Bits);

        // Then: source validation refuses before a destination value is returned.
        assert_eq!(binary32, Err(ScalarConversionError::NonFiniteSource));
        assert_eq!(bfloat16, Err(ScalarConversionError::NonFiniteSource));
    }

    #[test]
    fn should_refuse_after_rounding_when_finite_source_overflows_destination() {
        // Given: the exact finite overflow-midpoint witness for each destination.
        let binary32_source = f64::from_bits(0x47EF_FFFF_F000_0000);
        let bfloat16_source = f64::from_bits(0x47EF_F000_0000_0000);

        // When: scalar conversion rounds both values directly.
        let binary32 = convert_scalar(binary32_source, Binary32Bits);
        let bfloat16 = convert_scalar(bfloat16_source, BFloat16Bits);

        // Then: destination infinity is refused instead of becoming a successful result.
        assert_eq!(binary32, Err(ScalarConversionError::NonFiniteResult));
        assert_eq!(bfloat16, Err(ScalarConversionError::NonFiniteResult));
    }
}

#[cfg(test)]
mod when_binary64_is_rounded_directly_to_binary32 {
    use rstest::rstest;

    use super::direct_round_binary64_to_binary32_bits;

    #[rstest]
    #[case::positive_zero(0x0000_0000_0000_0000, 0x0000_0000)]
    #[case::negative_zero(0x8000_0000_0000_0000, 0x8000_0000)]
    #[case::below_even_midpoint(0x3FF0_0000_0FFF_FFFF, 0x3F80_0000)]
    #[case::even_midpoint(0x3FF0_0000_1000_0000, 0x3F80_0000)]
    #[case::above_even_midpoint(0x3FF0_0000_1000_0001, 0x3F80_0001)]
    #[case::odd_lower_midpoint(0x3FF0_0000_3000_0000, 0x3F80_0002)]
    #[case::negative_even_midpoint(0xBFF0_0000_1000_0000, 0xBF80_0000)]
    #[case::zero_subnormal_midpoint(0x3690_0000_0000_0000, 0x0000_0000)]
    #[case::above_zero_subnormal_midpoint(0x3690_0000_0000_0001, 0x0000_0001)]
    #[case::below_subnormal_normal_midpoint(0x380F_FFFF_DFFF_FFFF, 0x007F_FFFF)]
    #[case::subnormal_normal_midpoint(0x380F_FFFF_E000_0000, 0x0080_0000)]
    #[case::above_subnormal_normal_midpoint(0x380F_FFFF_E000_0001, 0x0080_0000)]
    #[case::normal_carry(0x3FFF_FFFF_FFFF_FFFF, 0x4000_0000)]
    #[case::below_finite_overflow_midpoint(0x47EF_FFFF_EFFF_FFFF, 0x7F7F_FFFF)]
    #[case::finite_overflow_midpoint(0x47EF_FFFF_F000_0000, 0x7F80_0000)]
    fn should_match_shared_kat_bits_when_direct_route_executes(
        #[case] source_bits: u64,
        #[case] expected_bits: u32,
    ) {
        // Given: one frozen fp64-to-fp32 direct-RNE conversion KAT row.
        let source = f64::from_bits(source_bits);

        // When: binary64 is rounded directly to binary32 storage bits.
        let observed_bits = direct_round_binary64_to_binary32_bits(source);

        // Then: the output matches the frozen destination bits exactly.
        assert_eq!(observed_bits, expected_bits);
    }
}

#[cfg(test)]
mod when_binary64_is_rounded_directly_to_bfloat16 {
    use rstest::rstest;

    use super::direct_round_binary64_to_bfloat16_bits;

    #[rstest]
    #[case::positive_zero(0x0000_0000_0000_0000, 0x0000)]
    #[case::negative_zero(0x8000_0000_0000_0000, 0x8000)]
    #[case::below_even_midpoint(0x3FF0_0FFF_FFFF_FFFF, 0x3F80)]
    #[case::even_midpoint(0x3FF0_1000_0000_0000, 0x3F80)]
    #[case::above_even_midpoint(0x3FF0_1000_0000_0001, 0x3F81)]
    #[case::odd_lower_midpoint(0x3FF0_3000_0000_0000, 0x3F82)]
    #[case::negative_even_midpoint(0xBFF0_1000_0000_0000, 0xBF80)]
    #[case::zero_subnormal_midpoint(0x3790_0000_0000_0000, 0x0000)]
    #[case::above_zero_subnormal_midpoint(0x3790_0000_0000_0001, 0x0001)]
    #[case::below_subnormal_normal_midpoint(0x380F_DFFF_FFFF_FFFF, 0x007F)]
    #[case::subnormal_normal_midpoint(0x380F_E000_0000_0000, 0x0080)]
    #[case::above_subnormal_normal_midpoint(0x380F_E000_0000_0001, 0x0080)]
    #[case::normal_carry(0x3FFF_FFFF_FFFF_FFFF, 0x4000)]
    #[case::finite_overflow_midpoint(0x47EF_F000_0000_0000, 0x7F80)]
    fn should_match_shared_kat_bits_when_direct_route_executes(
        #[case] source_bits: u64,
        #[case] expected_bits: u16,
    ) {
        // Given: one frozen fp64-to-bf16 direct-RNE conversion KAT row.
        let source = f64::from_bits(source_bits);

        // When: binary64 is rounded directly to bfloat16 storage bits.
        let observed_bits = direct_round_binary64_to_bfloat16_bits(source);

        // Then: the output matches the frozen destination bits exactly.
        assert_eq!(observed_bits, expected_bits);
    }
}

#[cfg(test)]
mod when_binary64_to_bfloat16_would_use_a_binary32_intermediate {
    use rstest::rstest;

    use super::{direct_round_binary64_to_bfloat16_bits, direct_round_binary64_to_binary32_bits};

    #[rstest]
    #[case::above_even_midpoint_erased_by_binary32(0x3FF0_1000_0800_0000, 0x3F81, 0x3F80)]
    #[case::below_odd_midpoint_erased_by_binary32(0x3FF0_2FFF_F800_0000, 0x3F81, 0x3F82)]
    #[case::above_zero_subnormal_midpoint_erased_by_binary32(0x3790_0008_0000_0000, 0x0001, 0x0000)]
    fn should_discriminate_double_rounding_when_intermediate_route_is_attempted(
        #[case] source_bits: u64,
        #[case] expected_direct_bits: u16,
        #[case] expected_via_binary32_bits: u16,
    ) {
        // Given: one frozen witness where direct and double-rounded bfloat16 differ.
        let source = f64::from_bits(source_bits);

        // When: the direct route and forbidden binary32-intermediate path are evaluated.
        let direct_bits = direct_round_binary64_to_bfloat16_bits(source);
        let intermediate_bits = direct_round_binary64_to_binary32_bits(source);
        let via_binary32_bits =
            direct_round_binary64_to_bfloat16_bits(f64::from(f32::from_bits(intermediate_bits)));

        // Then: both answers match the witness and remain observably different.
        assert_eq!(direct_bits, expected_direct_bits);
        assert_eq!(via_binary32_bits, expected_via_binary32_bits);
        assert_ne!(direct_bits, via_binary32_bits);
    }
}
