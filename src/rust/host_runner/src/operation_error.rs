//! Existing protocol failure classes for graph/update operations; numerical failures stay distinct.

use kamerton_host_parameters::{EngineStateError, ParameterInitializationError};
mod codec;
mod reset;

#[derive(Debug)]
/// Existing protocol failure classes for shared host state and authentication mechanisms.
pub enum OperationFailureClass {
    /// Usage/configuration authority refusal.
    Usage,
    /// Artifact I/O, byte authentication, or format refusal.
    Io,
    /// Actual nonfinite value observation.
    NonFinite,
    /// Reached-operation failure.
    Failed,
    /// Explicitly unfinished reached operation, never success.
    Unimplemented,
}

#[derive(Debug)]
/// Exact failure class and explanation; engine adapters retain numerical/route projections.
pub struct OperationFailure {
    /// Closed failure class.
    pub class: OperationFailureClass,
    /// Retained explanation.
    pub message: String,
}

impl std::fmt::Display for OperationFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for OperationFailure {}

impl From<kamerton_runner_support::ordinary_session::SessionError> for OperationFailure {
    fn from(error: kamerton_runner_support::ordinary_session::SessionError) -> Self {
        use kamerton_runner_support::ordinary_session::SessionError;
        match error {
            SessionError::Usage => Self::usage("ordinary session control or work bound differs"),
            SessionError::Io => Self::io("ordinary session frame transport failed"),
        }
    }
}

impl From<kamerton_contracts::v1::ProtocolJsonError> for OperationFailure {
    fn from(value: kamerton_contracts::v1::ProtocolJsonError) -> Self {
        Self::failed(value)
    }
}

impl OperationFailure {
    /// Constructs an authority/usage refusal.
    pub fn usage(message: impl ToString) -> Self {
        Self {
            class: OperationFailureClass::Usage,
            message: message.to_string(),
        }
    }

    /// Constructs an I/O/authentication/format refusal.
    pub fn io(message: impl ToString) -> Self {
        Self {
            class: OperationFailureClass::Io,
            message: message.to_string(),
        }
    }

    /// Constructs a truthful unfinished-operation refusal.
    pub fn unimplemented(message: impl ToString) -> Self {
        Self {
            class: OperationFailureClass::Unimplemented,
            message: message.to_string(),
        }
    }

    /// Constructs a reached-operation failure.
    pub fn failed(message: impl ToString) -> Self {
        Self {
            class: OperationFailureClass::Failed,
            message: message.to_string(),
        }
    }
}

impl From<EngineStateError> for OperationFailure {
    fn from(value: EngineStateError) -> Self {
        let class = match &value {
            EngineStateError::ParameterMaterialization(
                ParameterInitializationError::NonFiniteValue,
            ) => OperationFailureClass::NonFinite,
            EngineStateError::TensorPack(_)
            | EngineStateError::ArtifactByteCountMismatch { .. } => OperationFailureClass::Io,
            EngineStateError::ParameterInventoryMismatch | EngineStateError::Configuration(_) => {
                OperationFailureClass::Usage
            }
            _ => OperationFailureClass::Failed,
        };
        Self {
            class,
            message: value.to_string(),
        }
    }
}
