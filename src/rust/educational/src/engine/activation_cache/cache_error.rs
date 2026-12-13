//! Typed activation-cache failures: construction refusals, and native import/export failures that
//! preserve format, identity and numeric distinctions.

use crate::kernels::OperatorError;

/// Failure to decode, authenticate, or bind a retained native activation cache.
#[derive(Debug)]
pub enum CacheArtifactError {
    /// The authenticated TensorPack or its closed engine-owned record set is malformed.
    Format(String),
    /// A well-formed cache does not belong to the supplied engine/configuration/batch.
    IdentityMismatch,
    /// Native tensor storage or cache authority refused the operation.
    Operator(OperatorError),
}

impl CacheArtifactError {
    pub(in crate::engine) fn format(error: impl ToString) -> Self {
        Self::Format(error.to_string())
    }
}

impl From<OperatorError> for CacheArtifactError {
    fn from(error: OperatorError) -> Self {
        Self::Operator(error)
    }
}

impl std::fmt::Display for CacheArtifactError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Format(message) => write!(formatter, "invalid native cache: {message}"),
            Self::IdentityMismatch => formatter.write_str("native cache identity differs"),
            Self::Operator(error) => write!(formatter, "native cache refused: {error}"),
        }
    }
}

impl std::error::Error for CacheArtifactError {}

/// One refusal while constructing an engine-owned activation cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationCacheError {
    /// The supplied batch identity is not a valid bounded ASCII identifier.
    InvalidBatchIdentity,
}

impl std::fmt::Display for ActivationCacheError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidBatchIdentity => {
                formatter.write_str("batch identity must be a validated ASCII identifier")
            }
        }
    }
}

impl std::error::Error for ActivationCacheError {}
