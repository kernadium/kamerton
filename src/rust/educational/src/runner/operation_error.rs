//! rust_educational projects only its own graph errors; shared host failure classes retain their owner.

use crate::engine::GraphExecutionError;
use crate::kernels::OperatorError;
pub(super) use kamerton_host_runner::operation_error::{OperationFailure, OperationFailureClass};

impl From<GraphExecutionError> for OperationFailure {
    fn from(value: GraphExecutionError) -> Self {
        let class = match value {
            GraphExecutionError::Operator(OperatorError::NonFiniteValue) => {
                OperationFailureClass::NonFinite
            }
            GraphExecutionError::Operator(OperatorError::ExtentOverflow)
            | GraphExecutionError::ActivationCache(_) => OperationFailureClass::Failed,
            _ => OperationFailureClass::Usage,
        };
        Self {
            class,
            message: value.to_string(),
        }
    }
}
