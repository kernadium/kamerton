//! Typed refusals for rust_burn optimizer-state construction.

use kamerton_configuration::ConfigurationError;

use super::{OptimizerParameterSourceError, OptimizerStateAllocationError};

/// One refusal before a complete fresh rust_burn optimizer state is observable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateError {
    /// The admitted configuration could not reproduce its authenticated bytes.
    Configuration(ConfigurationError),
    /// The configuration is graph-only and has no optimizer record.
    MissingOptimizerConfiguration,
    /// The parameter observation port refused.
    ParameterSource(OptimizerParameterSourceError),
    /// The observed parameter inventory differs from the canonical plan.
    ParameterPlanMismatch,
    /// A required configuration or generation identity is malformed.
    InvalidAuthorityIdentity,
    /// The allocation adapter is bound to a different configuration or generation.
    AllocationAuthorityMismatch,
    /// The parameter source or adapter authority changed during construction.
    AuthorityChanged,
    /// A count, element extent, byte extent, or cohort count is not representable.
    ExtentUnrepresentable,
    /// Complete private state metadata could not be reserved.
    AllocationFailed,
    /// The consumer-owned resident allocation adapter refused.
    Allocation(OptimizerStateAllocationError),
}

kamerton_host_optimizer::impl_resident_state_error_traits!(
    OptimizerStateError,
    source: OptimizerParameterSourceError,
    config_prefix: "configuration refused: ",
    source_prefix: "parameter source refused: ",
    allocation: OptimizerStateAllocationError,
    allocation_prefix: "optimizer allocation refused: ",
    static_variants: [
        MissingOptimizerConfiguration => "optimizer state requires an optimizer configuration",
        ParameterPlanMismatch => "parameter source differs from the canonical inventory",
        InvalidAuthorityIdentity => "optimizer authority identity is malformed",
        AllocationAuthorityMismatch => "optimizer allocation adapter is bound to different configuration authority",
        AuthorityChanged => "optimizer construction authority changed during allocation",
        ExtentUnrepresentable => "optimizer state extent is not representable",
        AllocationFailed => "complete optimizer state metadata allocation failed",
    ]
);
