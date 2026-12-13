//! Typed refusals for host parameter-state projection and adoption.

use core::fmt;

use kamerton_tensorpack::TensorPackError;

use super::super::ParameterInitializationError;
use crate::configuration::ConfigurationError;

/// One typed refusal from an engine-owned parameter-state projection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EngineStateError {
    /// A caller supplied another model to an already model-bound engine owner.
    ModelConfigurationMismatch,
    /// The supplied byte slice does not have its declared complete extent.
    ArtifactByteCountMismatch {
        /// Byte count declared by the artifact identity.
        declared: u64,
        /// Byte count observed at the load boundary.
        actual: u64,
    },
    /// The configuration-owned parameter plan refused materialization.
    Configuration(ConfigurationError),
    /// A complete state extent or budget overflowed its checked integer domain.
    ResourceBudgetOverflow,
    /// Current or decoded parameters disagree with the configuration-owned inventory.
    ParameterInventoryMismatch,
    /// A decoded parameter could not become finite privately owned engine storage.
    ParameterMaterialization(ParameterInitializationError),
    /// Decoded parameter bytes do not produce the fingerprint declared by the artifact.
    ParameterFingerprintMismatch,
    /// A staged transaction does not bind a distinct successor of the current generation.
    ParameterGenerationMismatch,
    /// The shared TensorPack codec refused authentication or canonical bytes.
    TensorPack(TensorPackError),
}

impl From<ParameterInitializationError> for EngineStateError {
    fn from(value: ParameterInitializationError) -> Self {
        Self::ParameterMaterialization(value)
    }
}

impl fmt::Display for EngineStateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelConfigurationMismatch => {
                formatter.write_str("engine-state model disagrees with the engine owner")
            }
            Self::ArtifactByteCountMismatch { declared, actual } => write!(
                formatter,
                "engine-state byte count is {actual}; artifact declares {declared}"
            ),
            Self::Configuration(error) => write!(formatter, "engine-state plan refused: {error}"),
            Self::ResourceBudgetOverflow => {
                formatter.write_str("engine-state resource budget overflowed")
            }
            Self::ParameterInventoryMismatch => formatter.write_str(
                "engine-state parameter inventory disagrees with its configuration-owned plan",
            ),
            Self::ParameterMaterialization(error) => {
                write!(
                    formatter,
                    "engine-state parameter materialization refused: {error}"
                )
            }
            Self::ParameterFingerprintMismatch => formatter
                .write_str("engine-state bytes do not match the declared parameter fingerprint"),
            Self::ParameterGenerationMismatch => {
                formatter.write_str("engine-state transaction parameter generations disagree")
            }
            Self::TensorPack(error) => {
                write!(formatter, "engine-state TensorPack refused: {error}")
            }
        }
    }
}

/// Implements shared `From` conversions and `Error::source` for engine checkpoint errors.
#[macro_export]
macro_rules! impl_engine_state_error_traits {
    (common $error:ty) => {
        impl From<$crate::configuration::ConfigurationError> for $error {
            fn from(value: $crate::configuration::ConfigurationError) -> Self {
                Self::Configuration(value)
            }
        }

        impl From<$crate::tensorpack::TensorPackError> for $error {
            fn from(value: $crate::tensorpack::TensorPackError) -> Self {
                Self::TensorPack(value)
            }
        }

        impl std::error::Error for $error {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                match self {
                    Self::Configuration(error) => Some(error),
                    Self::ParameterMaterialization(error) => Some(error),
                    Self::TensorPack(error) => Some(error),
                    _ => None,
                }
            }
        }
    };
    ($error:ty, init_error: $init_error:ty) => {
        $crate::impl_engine_state_error_traits!(common $error);

        impl From<$init_error> for $error {
            fn from(value: $init_error) -> Self {
                Self::ParameterMaterialization(value)
            }
        }

        impl From<$crate::ParameterInitializationError> for $error {
            fn from(value: $crate::ParameterInitializationError) -> Self {
                Self::ParameterMaterialization(value.into())
            }
        }

        impl From<$crate::EngineStateError> for $error {
            fn from(value: $crate::EngineStateError) -> Self {
                match value {
                    $crate::EngineStateError::ArtifactByteCountMismatch { declared, actual } => {
                        Self::ArtifactByteCountMismatch { declared, actual }
                    }
                    $crate::EngineStateError::Configuration(error) => Self::Configuration(error),
                    $crate::EngineStateError::ResourceBudgetOverflow => {
                        Self::ResourceBudgetOverflow
                    }
                    $crate::EngineStateError::ModelConfigurationMismatch
                    | $crate::EngineStateError::ParameterInventoryMismatch => {
                        Self::ParameterInventoryMismatch
                    }
                    $crate::EngineStateError::ParameterMaterialization(error) => {
                        Self::ParameterMaterialization(error.into())
                    }
                    $crate::EngineStateError::ParameterFingerprintMismatch
                    | $crate::EngineStateError::ParameterGenerationMismatch => {
                        Self::ParameterGenerationMismatch
                    }
                    $crate::EngineStateError::TensorPack(error) => Self::TensorPack(error),
                }
            }
        }
    };
}

crate::impl_engine_state_error_traits!(common EngineStateError);
