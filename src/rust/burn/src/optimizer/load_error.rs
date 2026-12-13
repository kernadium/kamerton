//! Typed refusals for a complete rust_burn optimizer-state upload candidate.

use core::fmt;

use super::{OptimizerStateAllocationError, OptimizerStepError};

/// One refusal before an authenticated optimizer-state upload becomes observable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateLoadError {
    /// The current live optimizer state no longer matches its configuration and generation.
    State(OptimizerStepError),
    /// A record name, shape, dtype, representation, or count differs from the live inventory.
    InventoryMismatch,
    /// One persisted value violates its role-specific finite or numeric domain.
    InvalidNumericDomain(&'static str),
    /// A valid numeric execution value or q8 scale is NaN or infinity.
    NonFiniteStateValue,
    /// A count, payload, or metadata extent cannot be represented.
    ExtentUnrepresentable,
    /// Complete private candidate metadata could not be reserved.
    AllocationFailed,
    /// The consumer-owned upload adapter refused a fresh allocation.
    Allocation(OptimizerStateAllocationError),
    /// Adapter or live generation authority changed during private candidate construction.
    AuthorityChanged,
}

impl From<OptimizerStepError> for OptimizerStateLoadError {
    fn from(error: OptimizerStepError) -> Self {
        Self::State(error)
    }
}

impl From<OptimizerStateAllocationError> for OptimizerStateLoadError {
    fn from(error: OptimizerStateAllocationError) -> Self {
        Self::Allocation(error)
    }
}

impl fmt::Display for OptimizerStateLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => write!(formatter, "optimizer load state refused: {error}"),
            Self::Allocation(error) => write!(formatter, "optimizer load adapter refused: {error}"),
            Self::InvalidNumericDomain(role) => {
                write!(
                    formatter,
                    "optimizer load numeric domain is invalid: {role}"
                )
            }
            Self::NonFiniteStateValue => {
                formatter.write_str("optimizer load state contains a nonfinite value")
            }
            Self::InventoryMismatch => {
                formatter.write_str("optimizer load inventory does not match the live state")
            }
            Self::ExtentUnrepresentable => {
                formatter.write_str("optimizer load extent is not representable")
            }
            Self::AllocationFailed => {
                formatter.write_str("optimizer load metadata allocation failed")
            }
            Self::AuthorityChanged => {
                formatter.write_str("optimizer load authority changed during upload")
            }
        }
    }
}

impl std::error::Error for OptimizerStateLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::Allocation(error) => Some(error),
            Self::InventoryMismatch
            | Self::NonFiniteStateValue
            | Self::InvalidNumericDomain(_)
            | Self::ExtentUnrepresentable
            | Self::AllocationFailed
            | Self::AuthorityChanged => None,
        }
    }
}
