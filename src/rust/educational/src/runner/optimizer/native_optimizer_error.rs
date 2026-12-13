//! Typed native composition refusals; no additional protocol error taxonomy.

use core::fmt;

use crate::engine::{EngineStateError, GraphExecutionError};
use crate::optimizer::OptimizerStepError;

use super::super::{RequestDispatchError, RequestParseError};

/// One refusal from native graph/optimizer composition before complete paired adoption.
#[derive(Debug)]
pub enum NativeOptimizerError {
    /// Existing graph execution refused an input or its one-use authority.
    Graph(GraphExecutionError),
    /// Existing engine checkpoint or parameter-candidate authentication refused.
    Engine(EngineStateError),
    /// Existing optimizer input, state, or transaction authentication refused.
    Optimizer(OptimizerStepError),
    /// The admitted execution identity is unsupported by this runner.
    Execution(RequestDispatchError),
    /// The admitted execution record could not be projected into the runner DTO.
    Request(RequestParseError),
}

impl From<GraphExecutionError> for NativeOptimizerError {
    fn from(value: GraphExecutionError) -> Self {
        Self::Graph(value)
    }
}

impl From<EngineStateError> for NativeOptimizerError {
    fn from(value: EngineStateError) -> Self {
        Self::Engine(value)
    }
}

impl From<OptimizerStepError> for NativeOptimizerError {
    fn from(value: OptimizerStepError) -> Self {
        Self::Optimizer(value)
    }
}

impl From<crate::configuration::ConfigurationError> for NativeOptimizerError {
    fn from(value: crate::configuration::ConfigurationError) -> Self {
        Self::Optimizer(value.into())
    }
}

impl From<RequestDispatchError> for NativeOptimizerError {
    fn from(value: RequestDispatchError) -> Self {
        Self::Execution(value)
    }
}

impl From<RequestParseError> for NativeOptimizerError {
    fn from(value: RequestParseError) -> Self {
        Self::Request(value)
    }
}

impl fmt::Display for NativeOptimizerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "native optimizer graph refused: {error}"),
            Self::Engine(error) => write!(formatter, "native optimizer engine refused: {error}"),
            Self::Optimizer(error) => write!(formatter, "native optimizer refused: {error}"),
            Self::Execution(error) => {
                write!(formatter, "native optimizer execution refused: {error}")
            }
            Self::Request(error) => {
                write!(formatter, "native optimizer configuration refused: {error}")
            }
        }
    }
}

impl std::error::Error for NativeOptimizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            Self::Engine(error) => Some(error),
            Self::Optimizer(error) => Some(error),
            Self::Execution(error) => Some(error),
            Self::Request(error) => Some(error),
        }
    }
}
