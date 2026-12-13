//! Consumer-owned observation port over one immutable parameter generation.

pub use kamerton_host_optimizer::OptimizerParameterDescriptor;

use super::OptimizerParameterSourceError;

/// Bounded optimizer-owned view of one immutable, finite binary32 parameter registry.
///
/// Implementors attest that values were validated by the producing engine before this view was
/// created. The optimizer authenticates count, generation, order, names, and shapes twice around
/// descriptor traversal without importing the engine implementation.
pub trait OptimizerParameterSource {
    /// Observes the complete parameter count.
    ///
    /// # Errors
    ///
    /// Returns a source refusal when the observation is unavailable.
    fn parameter_count(&self) -> Result<u64, OptimizerParameterSourceError>;

    /// Observes the lowercase SHA-256 generation identity.
    ///
    /// # Errors
    ///
    /// Returns a source refusal when the observation is unavailable.
    fn parameter_generation_id(&self) -> Result<String, OptimizerParameterSourceError>;

    /// Observes one descriptor in provider order.
    ///
    /// # Errors
    ///
    /// Returns a source refusal when the indexed observation is unavailable.
    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerParameterDescriptor, OptimizerParameterSourceError>;
}
