//! Admitted strict scalar operations for deterministic binary32 normal conversion.

use super::RandomInputError;
mod assessment;
use super::core_math_logarithm::{
    PORT_REVISION, UPSTREAM_REVISION, UPSTREAM_SOURCE_SHA256, logarithm,
};
pub use assessment::{StrictScalarAssessment, StrictScalarWitnessResult};

const BATTERY_REVISION: &str = "strict_scalar_semantics_battery_v1";
const FINITE_LOGARITHM_ROWS: [(u32, u32); 12] = [
    (0x0000_0001, 0xC2CE_8ED0),
    (0x007F_FFFF, 0xC2AE_AC50),
    (0x0080_0000, 0xC2AE_AC50),
    (0x0080_0001, 0xC2AE_AC50),
    (0x3F00_0000, 0xBF31_7218),
    (0x3F35_04F3, 0xBEB1_7219),
    (0x3F7F_FFFF, 0xB380_0000),
    (0x3F80_0000, 0x0000_0000),
    (0x3F80_0001, 0x33FF_FFFF),
    (0x4000_0000, 0x3F31_7218),
    (0x4120_0001, 0x4013_5D8E),
    (0x7F7F_FFFF, 0x42B1_7218),
];

/// Identified strict binary32 operations required by the finite normal sampler.
pub trait NormalMath {
    /// Returns the immutable provider and evidence identity.
    fn identity(&self) -> &str;

    /// Returns correctly rounded binary32 `log(value)` on the positive finite domain.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when the operation cannot be evaluated lawfully.
    fn log32(&mut self, value: f32) -> Result<f32, RandomInputError>;

    /// Returns binary32 `numerator / denominator` with ties-to-even rounding.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal for nonfinite operands or a zero denominator.
    fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError>;

    /// Returns the correctly rounded binary32 square root of a nonnegative finite value.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal for a negative nonzero or nonfinite value.
    fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError>;
}

/// Production provider admitted only after the frozen 25-witness scalar-semantics battery passes.
#[derive(Debug)]
pub struct StrictNormalMath {
    identity: &'static str,
}

impl StrictNormalMath {
    /// Exact implementation and witness-battery identity required by production initialization.
    pub const IDENTITY: &str = "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_rust_core_math_logf_port_v1_strict_scalar_semantics_battery_v1";

    /// Assesses the current runtime once and returns a provider only when every witness passes.
    ///
    /// # Errors
    ///
    /// Returns [`RandomInputError::StrictScalarSemanticsUnsupported`] on the first mismatch.
    pub fn admit() -> Result<Self, RandomInputError> {
        if Self::assess()?.supported() {
            Ok(Self {
                identity: Self::IDENTITY,
            })
        } else {
            Err(RandomInputError::StrictScalarSemanticsUnsupported)
        }
    }

    /// Executes and retains the complete protocol-free frozen scalar witness battery.
    ///
    /// # Errors
    /// Returns a typed numerical refusal if a strict operation cannot be evaluated.
    pub fn assess() -> Result<StrictScalarAssessment, RandomInputError> {
        assessment::execute()
    }

    /// Returns the frozen finite logarithm inputs and expected scalar bits in battery order.
    #[must_use]
    pub const fn finite_logarithm_rows() -> &'static [(u32, u32); 12] {
        &FINITE_LOGARITHM_ROWS
    }
}

impl NormalMath for StrictNormalMath {
    fn identity(&self) -> &str {
        let _ = (
            UPSTREAM_REVISION,
            UPSTREAM_SOURCE_SHA256,
            PORT_REVISION,
            BATTERY_REVISION,
        );
        self.identity
    }

    fn log32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        logarithm(value)
    }

    fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError> {
        if !numerator.is_finite()
            || !denominator.is_finite()
            || denominator.to_bits() & 0x7FFF_FFFF == 0
        {
            return Err(RandomInputError::StrictNormalMathInputInvalid);
        }
        Ok(divide(numerator, denominator))
    }

    fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        let bits = value.to_bits();
        if !value.is_finite() || (bits & 0x8000_0000 != 0 && bits & 0x7FFF_FFFF != 0) {
            return Err(RandomInputError::StrictNormalMathInputInvalid);
        }
        Ok(square_root(value))
    }
}

#[inline(never)]
fn add_then_subtract_f64(large: f64, increment: f64) -> f64 {
    let rounded = large + increment;
    rounded - large
}

#[inline(never)]
fn add_then_subtract_f32(large: f32, increment: f32) -> f32 {
    let rounded = large + increment;
    rounded - large
}

#[inline(never)]
fn multiply_then_add(left: f64, right: f64, addend: f64) -> f64 {
    let rounded = left * right;
    rounded + addend
}

#[inline(never)]
fn square_then_add(first: f32, second: f32) -> f32 {
    let first_squared = first * first;
    let second_squared = second * second;
    first_squared + second_squared
}

#[inline(never)]
fn add_f32(left: f32, right: f32) -> f32 {
    left + right
}

#[inline(never)]
fn divide(numerator: f32, denominator: f32) -> f32 {
    numerator / denominator
}

#[inline(never)]
fn square_root(value: f32) -> f32 {
    value.sqrt()
}

#[cfg(test)]
mod when_strict_normal_math_is_used {
    use rstest::rstest;

    use super::{NormalMath, StrictNormalMath};
    use crate::RandomInputError;

    #[test]
    fn should_admit_when_every_scalar_witness_matches() {
        // Given: the current host and frozen 25-witness battery.

        // When: production strict math is assessed.
        let observed = StrictNormalMath::admit();

        // Then: this gated host admits the identified provider.
        assert_eq!(
            observed.as_ref().map(|provider| provider.identity()),
            Ok(StrictNormalMath::IDENTITY)
        );
    }

    #[rstest]
    #[case::one_third(0x3F80_0000, 0x4040_0000, 0x3EAA_AAAB)]
    #[case::negative_one_third(0xBF80_0000, 0x4040_0000, 0xBEAA_AAAB)]
    #[case::minimum_normal_half(0x0080_0000, 0x4000_0000, 0x0040_0000)]
    #[case::subnormal_tie_zero(0x0000_0001, 0x4000_0000, 0x0000_0000)]
    #[case::subnormal_tie_even(0x0000_0003, 0x4000_0000, 0x0000_0002)]
    #[case::overflow(0x7F7F_FFFF, 0x3F00_0000, 0x7F80_0000)]
    #[case::negative_zero(0x8000_0000, 0x4040_0000, 0x8000_0000)]
    fn should_match_frozen_bits_when_division_is_evaluated(
        #[case] numerator: u32,
        #[case] denominator: u32,
        #[case] expected: u32,
    ) -> Result<(), RandomInputError> {
        // Given: an admitted provider and retained division row.
        let mut math = StrictNormalMath::admit()?;

        // When: strict binary32 division is evaluated.
        let observed = math.divide32(f32::from_bits(numerator), f32::from_bits(denominator));

        // Then: exact bits match the retained row.
        assert_eq!(observed.map(f32::to_bits), Ok(expected));
        Ok(())
    }

    #[rstest]
    #[case::positive_zero(0x0000_0000, 0x0000_0000)]
    #[case::negative_zero(0x8000_0000, 0x8000_0000)]
    #[case::minimum_subnormal(0x0000_0001, 0x1A35_04F3)]
    #[case::maximum_subnormal(0x007F_FFFF, 0x1FFF_FFFF)]
    #[case::minimum_normal(0x0080_0000, 0x2000_0000)]
    #[case::one_half(0x3F00_0000, 0x3F35_04F3)]
    #[case::one(0x3F80_0000, 0x3F80_0000)]
    #[case::two(0x4000_0000, 0x3FB5_04F3)]
    #[case::three(0x4040_0000, 0x3FDD_B3D7)]
    #[case::maximum_finite(0x7F7F_FFFF, 0x5F7F_FFFF)]
    fn should_match_frozen_bits_when_square_root_is_evaluated(
        #[case] input: u32,
        #[case] expected: u32,
    ) -> Result<(), RandomInputError> {
        // Given: an admitted provider and retained square-root row.
        let mut math = StrictNormalMath::admit()?;

        // When: strict binary32 square root is evaluated.
        let observed = math.square_root32(f32::from_bits(input));

        // Then: exact bits match the retained row.
        assert_eq!(observed.map(f32::to_bits), Ok(expected));
        Ok(())
    }

    #[rstest]
    #[case::division_nonfinite(0x7F80_0000, 0x3F80_0000, false)]
    #[case::division_zero_denominator(0x3F80_0000, 0x8000_0000, false)]
    #[case::sqrt_negative(0xBF80_0000, 0, true)]
    #[case::sqrt_nonfinite(0x7F80_0000, 0, true)]
    fn should_refuse_when_operation_input_is_outside_domain(
        #[case] first: u32,
        #[case] second: u32,
        #[case] square_root_operation: bool,
    ) -> Result<(), RandomInputError> {
        // Given: one strict operation with an invalid operand.
        let mut math = StrictNormalMath::admit()?;

        // When: the operation validates its inputs.
        let observed = if square_root_operation {
            math.square_root32(f32::from_bits(first))
        } else {
            math.divide32(f32::from_bits(first), f32::from_bits(second))
        };

        // Then: it returns the closed typed refusal.
        assert_eq!(
            observed,
            Err(RandomInputError::StrictNormalMathInputInvalid)
        );
        Ok(())
    }
}
