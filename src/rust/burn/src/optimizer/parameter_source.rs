//! Backend-neutral observation of one immutable parameter generation.

use core::fmt;

pub use kamerton_host_optimizer::OptimizerParameterDescriptor;

/// One refusal from an immutable parameter observation port.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerParameterSourceError {
    /// The requested descriptor index is outside the observed inventory.
    IndexOutOfRange,
    /// Provider-owned metadata could not be copied.
    AllocationFailed,
}

impl fmt::Display for OptimizerParameterSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOutOfRange => formatter.write_str("parameter source index is out of range"),
            Self::AllocationFailed => {
                formatter.write_str("parameter source metadata allocation failed")
            }
        }
    }
}

impl std::error::Error for OptimizerParameterSourceError {}

/// Bounded optimizer-owned view of one immutable finite fp32 parameter registry.
pub trait OptimizerParameterSource {
    /// Observes the complete parameter count.
    ///
    /// # Errors
    ///
    /// Returns a typed provider refusal.
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError>;

    /// Observes the exact lowercase parameter-generation identity.
    ///
    /// # Errors
    ///
    /// Returns a typed provider refusal.
    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError>;

    /// Observes one descriptor in provider order.
    ///
    /// # Errors
    ///
    /// Returns a typed provider refusal.
    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError>;
}
