//! NUMERICS-001 finite-value validation.

use super::{BFloat16, DataTypeError, ElementDataType};

const BINARY32_EXPONENT_MASK: u32 = 0x7F80_0000;
const BFLOAT16_EXPONENT_MASK: u16 = 0x7F80;

/// Accepts one finite binary64 value and refuses NaN or either infinity.
///
/// # Errors
///
/// Returns [`DataTypeError::NonFiniteValue`] when `value` is non-finite.
pub const fn validate_binary64_finite(value: f64) -> Result<(), DataTypeError> {
    require(value.is_finite(), ElementDataType::Binary64)
}

/// Accepts one finite binary32 value and refuses NaN or either infinity.
///
/// # Errors
///
/// Returns [`DataTypeError::NonFiniteValue`] when `value` is non-finite.
pub const fn validate_binary32_finite(value: f32) -> Result<(), DataTypeError> {
    validate_binary32_finite_bits(value.to_bits())
}

/// Accepts finite binary32 storage bits and refuses every all-ones exponent.
///
/// # Errors
///
/// Returns [`DataTypeError::NonFiniteValue`] when `bits` encodes a non-finite value.
pub const fn validate_binary32_finite_bits(bits: u32) -> Result<(), DataTypeError> {
    require(
        bits & BINARY32_EXPONENT_MASK != BINARY32_EXPONENT_MASK,
        ElementDataType::Binary32,
    )
}

/// Accepts one finite bfloat16 value and refuses every all-ones exponent.
///
/// # Errors
///
/// Returns [`DataTypeError::NonFiniteValue`] when `value` is non-finite.
pub const fn validate_bfloat16_finite(value: BFloat16) -> Result<(), DataTypeError> {
    require(
        value.to_bits() & BFLOAT16_EXPONENT_MASK != BFLOAT16_EXPONENT_MASK,
        ElementDataType::BFloat16,
    )
}

const fn require(is_finite: bool, data_type: ElementDataType) -> Result<(), DataTypeError> {
    if is_finite {
        Ok(())
    } else {
        Err(DataTypeError::NonFiniteValue { data_type })
    }
}

#[cfg(test)]
mod when_finite_validation_receives_a_finite_value {
    use super::{
        BFloat16, validate_bfloat16_finite, validate_binary32_finite,
        validate_binary32_finite_bits, validate_binary64_finite,
    };

    #[test]
    fn should_accept_value_when_every_floating_representation_is_finite() {
        // Given: representative finite normal and subnormal floating values.
        let bfloat16 = BFloat16::from_bits(0x0001);

        // When: finite validation examines every supported representation.
        let observed = (
            validate_binary64_finite(f64::from_bits(1)),
            validate_binary32_finite(f32::from_bits(1)),
            validate_binary32_finite_bits(0x3F80_0000),
            validate_bfloat16_finite(bfloat16),
        );

        // Then: all finite values are accepted.
        assert_eq!(observed, (Ok(()), Ok(()), Ok(()), Ok(())));
    }
}

#[cfg(test)]
mod when_finite_validation_receives_a_nonfinite_value {
    use rstest::rstest;

    use super::{
        BFloat16, DataTypeError, ElementDataType, validate_bfloat16_finite,
        validate_binary32_finite_bits, validate_binary64_finite,
    };

    #[rstest]
    #[case::nan(0x7FF8_0000_0000_0001)]
    #[case::positive_infinity(0x7FF0_0000_0000_0000)]
    #[case::negative_infinity(0xFFF0_0000_0000_0000)]
    fn should_refuse_value_when_binary64_is_nonfinite(#[case] bits: u64) {
        // Given: binary64 bits encoding NaN or infinity.
        let value = f64::from_bits(bits);

        // When: finite validation examines the value.
        let observed = validate_binary64_finite(value);

        // Then: validation returns the binary64 non-finite refusal.
        assert_eq!(
            observed,
            Err(DataTypeError::NonFiniteValue {
                data_type: ElementDataType::Binary64,
            })
        );
    }

    #[rstest]
    #[case::nan(0x7FC0_0001)]
    #[case::positive_infinity(0x7F80_0000)]
    #[case::negative_infinity(0xFF80_0000)]
    fn should_refuse_bits_when_binary32_is_nonfinite(#[case] bits: u32) {
        // Given: binary32 bits encoding NaN or infinity.

        // When: finite validation examines the bits.
        let observed = validate_binary32_finite_bits(bits);

        // Then: validation returns the binary32 non-finite refusal.
        assert_eq!(
            observed,
            Err(DataTypeError::NonFiniteValue {
                data_type: ElementDataType::Binary32,
            })
        );
    }

    #[rstest]
    #[case::nan(0x7FC1)]
    #[case::positive_infinity(0x7F80)]
    #[case::negative_infinity(0xFF80)]
    fn should_refuse_value_when_bfloat16_is_nonfinite(#[case] bits: u16) {
        // Given: bfloat16 bits encoding NaN or infinity.
        let value = BFloat16::from_bits(bits);

        // When: finite validation examines the value.
        let observed = validate_bfloat16_finite(value);

        // Then: validation returns the bfloat16 non-finite refusal.
        assert_eq!(
            observed,
            Err(DataTypeError::NonFiniteValue {
                data_type: ElementDataType::BFloat16,
            })
        );
    }
}
