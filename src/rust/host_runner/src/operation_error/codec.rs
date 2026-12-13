//! Unchanged optimizer codec failure projection, moved from the rust_educational adapter.

use super::{OperationFailure, OperationFailureClass};
use kamerton_host_optimizer::{OptimizerStateCodecError, OptimizerStateError};

impl From<OptimizerStateCodecError> for OperationFailure {
    fn from(error: OptimizerStateCodecError) -> Self {
        let class = match &error {
            OptimizerStateCodecError::NonFiniteStateValue
            | OptimizerStateCodecError::State(OptimizerStateError::NonFiniteParameterValue) => {
                OperationFailureClass::NonFinite
            }
            OptimizerStateCodecError::CompatibilityMismatch(_)
            | OptimizerStateCodecError::InitializationLineageMismatch
            | OptimizerStateCodecError::ParameterGenerationMismatch
            | OptimizerStateCodecError::OptimizerVariantMismatch
            | OptimizerStateCodecError::InvalidStateValue => OperationFailureClass::Usage,
            _ => OperationFailureClass::Io,
        };
        Self {
            class,
            message: error.to_string(),
        }
    }
}
