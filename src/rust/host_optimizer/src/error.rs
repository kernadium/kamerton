//! Typed refusals for atomic optimizer-state construction.

use core::fmt;

use crate::configuration::ConfigurationError;

/// One refusal reported by an optimizer-owned parameter source operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterSourceError {
    /// The source could not provide the requested observation.
    Unavailable,
}

impl fmt::Display for ParameterSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => formatter.write_str("parameter source observation is unavailable"),
        }
    }
}

impl std::error::Error for ParameterSourceError {}

/// One refusal produced before a complete fresh optimizer state can be published.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerStateError {
    /// The configuration-owned parameter plan refused an operation.
    Configuration(ConfigurationError),
    /// The parameter source refused one required bounded observation.
    ParameterSource(ParameterSourceError),
    /// The parameter generation identity is not lowercase hexadecimal SHA-256.
    InvalidParameterGenerationId,
    /// The source count, order, name, or shape differs from the parameter plan.
    ParameterPlanMismatch,
    /// The source count or generation changed during authentication.
    ParameterSourceChanged,
    /// A source value is nonfinite or a requested block was not filled completely.
    NonFiniteParameterValue,
    /// A required state extent is not representable by this target.
    ExtentUnrepresentable,
    /// Complete candidate storage could not be reserved.
    AllocationFailed,
}

crate::impl_resident_state_error_traits!(
    OptimizerStateError,
    source: ParameterSourceError,
    config_prefix: "optimizer plan refused: ",
    source_prefix: "optimizer source refused: ",
    static_variants: [
        InvalidParameterGenerationId => "parameter generation identity must be 64 lowercase hexadecimal characters",
        ParameterPlanMismatch => "parameter source does not match the configuration-owned plan",
        ParameterSourceChanged => "parameter source changed during authentication",
        NonFiniteParameterValue => "parameter source contains an invalid binary32 value",
        ExtentUnrepresentable => "optimizer state extent is not representable on this target",
        AllocationFailed => "complete optimizer state allocation failed",
    ]
);
