//! Execution-profile adapter over the backend-free tensor-conversion rule.

#[cfg(test)]
pub(super) mod when_dtype_conversion_is_evaluated_tests;

use crate::data_type::{
    DataTypeError, ElementDataType, Tensor, TensorConversionTraversalError, TensorView,
    convert_tensor_values,
};

use super::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// Converts one complete logical tensor into fresh canonical compute storage.
///
/// The source is traversed directly in logical row-major order through its admitted descriptor.
/// Binary32 values remain exact on the binary32 route. The bfloat16 route either preserves finite
/// bfloat16 bits or rounds binary32 directly to bfloat16 with round-to-nearest-ties-to-even through
/// the shared data-type primitive. The complete destination remains private until every source load
/// and destination store succeeds, including equal-data-type conversions.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result when the destination/profile pair is not
/// exact, the source-to-destination route is not admitted, the source view cannot be traversed,
/// result extent arithmetic fails, or finite conversion fails.
pub fn dtype_conversion<Source: KernelStorage, Destination: KernelStorage>(
    source: &TensorView<'_, Source>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Destination>, OperatorError> {
    require_destination::<Destination>(execution_profile)?;
    require_source::<Source>(execution_profile)?;
    convert_tensor_values(source, |source_value| {
        let loaded = source_value.load().map_err(map_data_type_error)?;
        Destination::store(loaded).map_err(map_data_type_error)
    })
    .map_err(map_traversal_error)
}

fn require_destination<Destination: KernelStorage>(
    execution_profile: EducationalExecutionProfile,
) -> Result<(), OperatorError> {
    let expected = match execution_profile {
        EducationalExecutionProfile::Binary32Diagnostic => ElementDataType::Binary32,
        EducationalExecutionProfile::BFloat16Conformance => ElementDataType::BFloat16,
    };
    if Destination::ELEMENT_DATA_TYPE == expected {
        Ok(())
    } else {
        Err(OperatorError::UnsupportedDestinationDType)
    }
}

fn require_source<Source: KernelStorage>(
    execution_profile: EducationalExecutionProfile,
) -> Result<(), OperatorError> {
    let admitted = match execution_profile {
        EducationalExecutionProfile::Binary32Diagnostic => {
            Source::ELEMENT_DATA_TYPE == ElementDataType::Binary32
        }
        EducationalExecutionProfile::BFloat16Conformance => matches!(
            Source::ELEMENT_DATA_TYPE,
            ElementDataType::Binary32 | ElementDataType::BFloat16
        ),
    };
    if admitted {
        Ok(())
    } else {
        Err(OperatorError::UnsupportedSourceDType)
    }
}

fn map_traversal_error(error: TensorConversionTraversalError<OperatorError>) -> OperatorError {
    match error {
        TensorConversionTraversalError::Conversion(error) => error,
        TensorConversionTraversalError::ExtentOverflow => OperatorError::ExtentOverflow,
        TensorConversionTraversalError::UnsupportedView => OperatorError::UnsupportedView,
    }
}

fn map_data_type_error(error: DataTypeError) -> OperatorError {
    match error {
        DataTypeError::NonFiniteValue { .. } => OperatorError::NonFiniteValue,
    }
}
