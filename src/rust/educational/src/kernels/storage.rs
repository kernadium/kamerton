//! Shared required-rounding storage semantics for monomorphic educational kernels.

use crate::data_type::{
    BFloat16, DataTypeError, TensorElement, direct_round_binary64_to_bfloat16_bits,
    validate_bfloat16_finite, validate_binary32_finite,
};

use super::EducationalExecutionProfile;

/// A sealed scalar storage representation supported by educational graph kernels.
pub trait KernelStorage: private::Sealed + TensorElement + Copy {
    /// The single resolved educational profile authenticated for this storage representation.
    const EXECUTION_PROFILE: EducationalExecutionProfile;

    /// Widens one finite stored value into the binary32 accumulator representation.
    ///
    /// # Errors
    ///
    /// Returns [`DataTypeError`] when stored bits encode a nonfinite value.
    fn load(self) -> Result<f32, DataTypeError>;

    /// Rounds and validates one binary32 operation result into this storage representation.
    ///
    /// # Errors
    ///
    /// Returns [`DataTypeError`] when the input or rounded result is nonfinite.
    fn store(value: f32) -> Result<Self, DataTypeError>;
}

impl KernelStorage for f32 {
    const EXECUTION_PROFILE: EducationalExecutionProfile =
        EducationalExecutionProfile::Binary32Diagnostic;

    fn load(self) -> Result<f32, DataTypeError> {
        validate_binary32_finite(self)?;
        Ok(self)
    }

    fn store(value: f32) -> Result<Self, DataTypeError> {
        validate_binary32_finite(value)?;
        Ok(value)
    }
}

impl KernelStorage for BFloat16 {
    const EXECUTION_PROFILE: EducationalExecutionProfile =
        EducationalExecutionProfile::BFloat16Conformance;

    fn load(self) -> Result<f32, DataTypeError> {
        validate_bfloat16_finite(self)?;
        Ok(self.to_binary32())
    }

    fn store(value: f32) -> Result<Self, DataTypeError> {
        validate_binary32_finite(value)?;
        let stored = BFloat16::from_bits(direct_round_binary64_to_bfloat16_bits(f64::from(value)));
        validate_bfloat16_finite(stored)?;
        Ok(stored)
    }
}

mod private {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for crate::data_type::BFloat16 {}
}

#[cfg(test)]
mod when_bfloat16_kernel_storage_is_used {
    use rstest::rstest;

    use super::KernelStorage;
    use crate::data_type::{BFloat16, DataTypeError, ElementDataType};

    #[rstest]
    #[case::below_even_midpoint(0x3F80_7FFF, 0x3F80)]
    #[case::even_midpoint(0x3F80_8000, 0x3F80)]
    #[case::above_even_midpoint(0x3F80_8001, 0x3F81)]
    #[case::odd_lower_midpoint(0x3F81_8000, 0x3F82)]
    #[case::negative_even_midpoint(0xBF80_8000, 0xBF80)]
    fn should_round_to_nearest_even_when_binary32_value_is_stored(
        #[case] source_bits: u32,
        #[case] expected_bits: u16,
    ) {
        // Given: one exact finite binary32 value beside or at a bfloat16 midpoint.
        let source = f32::from_bits(source_bits);

        // When: the shared bfloat16 kernel boundary stores the value.
        let observed = <BFloat16 as KernelStorage>::store(source);

        // Then: the retained bits implement round-to-nearest-ties-to-even.
        assert_eq!(observed.map(BFloat16::to_bits), Ok(expected_bits));
    }

    #[test]
    fn should_refuse_when_finite_binary32_rounds_to_nonfinite_bfloat16() {
        // Given: the largest finite binary32 value, outside finite bfloat16 round-out range.
        let source = f32::from_bits(0x7F7F_FFFF);

        // When: the bfloat16 kernel store rounds the arithmetic result.
        let observed = <BFloat16 as KernelStorage>::store(source);

        // Then: infinity is refused rather than published.
        assert_eq!(
            observed,
            Err(DataTypeError::NonFiniteValue {
                data_type: ElementDataType::BFloat16,
            })
        );
    }
}
