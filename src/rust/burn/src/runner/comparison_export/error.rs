//! Typed refusals for complete rust_burn optimizer comparison materialization.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_tensorpack::TensorPackError;

/// Refusal before a complete comparison export becomes observable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnOptimizerComparisonExportError {
    /// The admitted configuration no longer reproduces its authenticated canonical bytes.
    Configuration(ConfigurationError),
    /// Candidate metadata or resident allocations do not form the closed canonical inventory.
    InventoryMismatch,
    /// Host metadata for the bounded inspection result could not be reserved.
    AllocationFailed,
    /// One device tensor had an unexpected dtype, shape, payload, or finite-value domain.
    InvalidDeviceTensor {
        /// Exact semantic record name at the refused boundary.
        canonical_name: String,
    },
    /// An otherwise well-typed materialized optimizer value contains NaN or infinity.
    NonFiniteDeviceTensor {
        /// Exact semantic record whose finite-value guard refused.
        canonical_name: String,
    },
    /// Burn refused the single complete candidate-read transaction.
    Runtime {
        /// Provider detail retained for diagnosis.
        detail: String,
    },
    /// The shared Rust-family TensorPack implementation refused canonical encoding.
    TensorPack(TensorPackError),
}

impl fmt::Display for BurnOptimizerComparisonExportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => {
                write!(
                    formatter,
                    "optimizer comparison configuration refused: {error}"
                )
            }
            Self::InventoryMismatch => {
                formatter.write_str("optimizer comparison export inventory mismatch")
            }
            Self::AllocationFailed => {
                formatter.write_str("optimizer comparison export metadata allocation failed")
            }
            Self::InvalidDeviceTensor { canonical_name } => write!(
                formatter,
                "optimizer comparison export device tensor {canonical_name} is invalid"
            ),
            Self::NonFiniteDeviceTensor { canonical_name } => write!(
                formatter,
                "optimizer comparison export device tensor {canonical_name} is nonfinite"
            ),
            Self::Runtime { detail } => {
                write!(
                    formatter,
                    "optimizer comparison export readback failed: {detail}"
                )
            }
            Self::TensorPack(error) => {
                write!(
                    formatter,
                    "optimizer comparison export TensorPack refused: {error}"
                )
            }
        }
    }
}

impl std::error::Error for BurnOptimizerComparisonExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::TensorPack(error) => Some(error),
            Self::InventoryMismatch
            | Self::AllocationFailed
            | Self::InvalidDeviceTensor { .. }
            | Self::NonFiniteDeviceTensor { .. }
            | Self::Runtime { .. } => None,
        }
    }
}

impl From<ConfigurationError> for BurnOptimizerComparisonExportError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<TensorPackError> for BurnOptimizerComparisonExportError {
    fn from(value: TensorPackError) -> Self {
        Self::TensorPack(value)
    }
}
