//! Typed refusals for authenticated optimizer-state checkpoint projection.

use core::fmt;

use kamerton_tensorpack::TensorPackError;

use super::{OptimizerStateAllocationError, OptimizerStateError, OptimizerStateLoadError};

/// One refusal before a complete owned optimizer-state artifact is returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateDumpError {
    /// The live parameter source or resident state authority was refused.
    State(OptimizerStateError),
    /// The consumer-owned checkpoint boundary refused synchronization or readback.
    Readback(OptimizerStateAllocationError),
    /// A privately staged member or descriptor failed its complete canonical reread.
    Artifact(OptimizerStateLoadError),
}

impl From<OptimizerStateError> for OptimizerStateDumpError {
    fn from(value: OptimizerStateError) -> Self {
        Self::State(value)
    }
}

impl From<OptimizerStateAllocationError> for OptimizerStateDumpError {
    fn from(value: OptimizerStateAllocationError) -> Self {
        Self::Readback(value)
    }
}

impl From<OptimizerStateLoadError> for OptimizerStateDumpError {
    fn from(value: OptimizerStateLoadError) -> Self {
        Self::Artifact(value)
    }
}

impl From<TensorPackError> for OptimizerStateDumpError {
    fn from(value: TensorPackError) -> Self {
        Self::Artifact(OptimizerStateLoadError::from(value))
    }
}

impl fmt::Display for OptimizerStateDumpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => {
                write!(formatter, "optimizer-state dump authority refused: {error}")
            }
            Self::Readback(error) => {
                write!(
                    formatter,
                    "optimizer-state checkpoint readback refused: {error}"
                )
            }
            Self::Artifact(error) => {
                write!(
                    formatter,
                    "optimizer-state staged artifact refused: {error}"
                )
            }
        }
    }
}

impl std::error::Error for OptimizerStateDumpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::Readback(error) => Some(error),
            Self::Artifact(error) => Some(error),
        }
    }
}
