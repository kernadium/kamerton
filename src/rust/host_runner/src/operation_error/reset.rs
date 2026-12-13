//! Reset failures retain the established usage, I/O, nonfinite and operation classes.

use super::{OperationFailure, OperationFailureClass};
use kamerton_host_optimizer::{OptimizerResetError, OptimizerStateError};

impl From<OptimizerResetError> for OperationFailure {
    fn from(error: OptimizerResetError) -> Self {
        if let OptimizerResetError::OptimizerState(error) = error {
            return error.into();
        }
        let class = match &error {
            OptimizerResetError::InvalidMaterial("nonfinite tensor value")
            | OptimizerResetError::ParameterState(OptimizerStateError::NonFiniteParameterValue) => {
                OperationFailureClass::NonFinite
            }
            OptimizerResetError::InvalidSelection | OptimizerResetError::InvalidAuthority(_) => {
                OperationFailureClass::Usage
            }
            _ => OperationFailureClass::Failed,
        };
        Self {
            class,
            message: error.to_string(),
        }
    }
}
