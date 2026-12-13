//! Existing native update/codec errors projected without suppressing numerical failures.

use super::super::NativeOptimizerError;
use super::super::operation_error::{OperationFailure, OperationFailureClass};
use crate::optimizer::{OptimizerStateCodecError, OptimizerStateError, OptimizerStepError};

impl From<NativeOptimizerError> for OperationFailure {
    fn from(error: NativeOptimizerError) -> Self {
        match error {
            NativeOptimizerError::Graph(error) => error.into(),
            NativeOptimizerError::Engine(error) => error.into(),
            NativeOptimizerError::Optimizer(error) => optimizer_failure(error),
            NativeOptimizerError::Execution(error) => Self::usage(error),
            NativeOptimizerError::Request(error) => Self::usage(error),
        }
    }
}

fn optimizer_failure(error: OptimizerStepError) -> OperationFailure {
    let class = match &error {
        OptimizerStepError::NonFinite(_)
        | OptimizerStepError::ParameterState(OptimizerStateError::NonFiniteParameterValue)
        | OptimizerStepError::OptimizerState(OptimizerStateCodecError::NonFiniteStateValue) => {
            OperationFailureClass::NonFinite
        }
        _ => OperationFailureClass::Failed,
    };
    OperationFailure {
        class,
        message: error.to_string(),
    }
}
