//! Shared consumer-owned staging port for atomic optimizer parameter candidates.

use core::fmt;

use super::OptimizerParameterSource;

/// A staging backend could not accept or complete one private parameter candidate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptimizerParameterUpdateError;

impl fmt::Display for OptimizerParameterUpdateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("staged optimizer parameter transaction refused")
    }
}

impl std::error::Error for OptimizerParameterUpdateError {}

/// Consumer-owned write port over one privately staged parameter generation.
pub trait OptimizerParameterUpdateTransaction {
    /// Returns the immutable source generation bound at transaction creation.
    fn source_parameter_generation_id(&self) -> &str;

    /// Writes one complete row-major block into private staged storage.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal without publishing partial state.
    fn write_parameter_block(
        &mut self,
        parameter_index: u64,
        element_offset: u64,
        values: &[f32],
    ) -> Result<(), OptimizerParameterUpdateError>;

    /// Completes private staging and yields an immutable candidate source with a fresh generation.
    ///
    /// PROTOCOL-001 requires a distinct transaction generation even when all parameter bytes remain
    /// unchanged. The owner derives that identity from authenticated transaction inputs, not from
    /// parameter bytes or the optimizer update count alone.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal without adopting any candidate.
    fn complete(
        self: Box<Self>,
    ) -> Result<Box<dyn OptimizerParameterSource>, OptimizerParameterUpdateError>;
}
