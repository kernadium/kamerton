//! Representation-only descriptor refusals; engine admission remains engine-owned.

use crate::ConfigurationError;
use core::fmt;
use kamerton_contracts::v1::OptimizerStateWireLexicalError;

/// Exact descriptor representation or containing-boundary authentication refusal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateArtifactError {
    /// Closed grammar, canonical spelling or variant/projection mismatch.
    InvalidDescriptor,
    /// Configuration digest is not canonical SHA-256.
    InvalidConfigurationSha256,
    /// Parameter generation is not canonical SHA-256.
    InvalidParameterGenerationId,
    /// Outer descriptor digest is not canonical SHA-256.
    InvalidDescriptorSha256,
    /// A declared extent is empty or exceeds the closed format bound.
    PayloadExtentOutOfBounds,
    /// A checked extent cannot be represented on the target.
    ResourceBudgetOverflow,
    /// Exact owned storage could not be reserved.
    AllocationFailed,
    /// Declared and actual descriptor extents disagree.
    DescriptorByteCountMismatch {
        /// Declared byte count.
        declared: u64,
        /// Actual byte count.
        actual: u64,
    },
    /// Exact bytes disagree with the external digest.
    DescriptorAuthenticationFailed,
    /// Closed compatibility projection refused.
    Configuration(ConfigurationError),
}

impl From<ConfigurationError> for OptimizerStateArtifactError {
    fn from(error: ConfigurationError) -> Self {
        Self::Configuration(error)
    }
}

impl From<OptimizerStateWireLexicalError> for OptimizerStateArtifactError {
    fn from(_error: OptimizerStateWireLexicalError) -> Self {
        Self::InvalidDescriptor
    }
}

impl fmt::Display for OptimizerStateArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "optimizer-state descriptor refused: {self:?}")
    }
}

impl std::error::Error for OptimizerStateArtifactError {}
