//! Typed refusals for rust_cubecl optimizer-state construction.

use core::fmt;

use kamerton_configuration::ConfigurationError;

use super::OptimizerStateAllocationError;

/// One refusal from an optimizer-owned parameter observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerParameterSourceError {
    /// The source could not provide the requested immutable observation.
    Unavailable,
}

impl fmt::Display for OptimizerParameterSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("optimizer parameter observation is unavailable")
    }
}

impl std::error::Error for OptimizerParameterSourceError {}

/// One refusal produced before a complete resident optimizer state is returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateError {
    /// The shared configuration-owned parameter plan refused construction.
    Configuration(ConfigurationError),
    /// The parameter source refused one observation.
    ParameterSource(OptimizerParameterSourceError),
    /// The generation identity is not lowercase SHA-256.
    InvalidParameterGenerationId,
    /// Parameter count, order, name, or shape differs from the configuration-owned plan.
    ParameterPlanMismatch,
    /// Parameter count or generation changed during authentication.
    ParameterSourceChanged,
    /// The complete state inventory cannot be represented by the host adapter.
    ExtentUnrepresentable,
    /// Optimizer-owned host metadata for the private candidate could not be reserved.
    AllocationFailed,
    /// The allocation provider refused the private candidate.
    Allocation(OptimizerStateAllocationError),
}

kamerton_host_optimizer::impl_resident_state_error_traits!(
    OptimizerStateError,
    source: OptimizerParameterSourceError,
    config_prefix: "optimizer plan refused: ",
    source_prefix: "optimizer parameter source refused: ",
    allocation: OptimizerStateAllocationError,
    allocation_prefix: "optimizer state allocation refused: ",
    static_variants: [
        InvalidParameterGenerationId => "parameter generation identity must be 64 lowercase hexadecimal characters",
        ParameterPlanMismatch => "optimizer parameter source does not match the configuration plan",
        ParameterSourceChanged => "optimizer parameter source changed during authentication",
        ExtentUnrepresentable => "optimizer state extent is not representable on this target",
        AllocationFailed => "complete optimizer state metadata allocation failed",
    ]
);
