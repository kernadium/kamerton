use core::fmt;

use kamerton_configuration::{ConfigurationError, OptimizerStateArtifactError};
use kamerton_contracts::v1::NeuronResetGenerationLedgerError;
use kamerton_tensorpack::TensorPackError;

use crate::{BurnEngineStateError, optimizer::OptimizerStateLoadError};

use super::super::BurnTrainingError;

/// One refusal before a complete rust_burn optimizer checkpoint replaces live resident state.
#[derive(Debug)]
pub enum BurnOptimizerStateLoadError {
    /// The retained admitted configuration no longer reproduces its canonical bytes.
    Configuration(ConfigurationError),
    /// Runner-owned configuration, parameter inventory, or generation authority did not join.
    Authority(BurnTrainingError),
    /// The outer descriptor's declared extent is zero or exceeds its closed bound.
    DescriptorExtentOutOfBounds,
    /// The outer descriptor digest is not canonical lowercase SHA-256.
    InvalidDescriptorSha256,
    /// The caller's descriptor extent differs from the complete borrowed bytes.
    DescriptorByteCountMismatch {
        /// Caller-declared byte count.
        declared: u64,
        /// Actual complete descriptor extent.
        actual: u64,
    },
    /// The complete descriptor bytes do not match their caller-supplied digest.
    DescriptorAuthenticationFailed,
    /// The descriptor does not exactly bind the live authority and both supplied members.
    DescriptorMismatch,
    /// The first unequal live compatibility field, in the owning contract's canonical order.
    CompatibilityMismatch(&'static str),
    /// Descriptor-declared member extent or digest does not authenticate the supplied bytes.
    PayloadAuthenticationFailed,
    /// The TensorPack extent differs from the sole complete live optimizer inventory.
    StateExtentMismatch {
        /// Exact extent derived from the live state descriptors.
        expected: u64,
        /// Actual supplied TensorPack extent.
        actual: u64,
    },
    /// The reset-continuity ledger exceeds the exact model-bound maximum.
    LedgerExtentOutOfBounds,
    /// The shared outer descriptor representation refused an expected value.
    Artifact(OptimizerStateArtifactError),
    /// The shared reset-continuity representation refused the ledger.
    Ledger(NeuronResetGenerationLedgerError),
    /// The shared TensorPack reader refused the complete state member.
    TensorPack(TensorPackError),
    /// The explicit parameter checkpoint readback could not derive its canonical content identity.
    ParameterCheckpoint(BurnEngineStateError),
    /// Optimizer-owned inventory, numeric validation, or private upload refused.
    State(OptimizerStateLoadError),
    /// Live runner authority changed after private candidate staging.
    AuthorityChanged,
    /// Complete private runner metadata could not be reserved.
    AllocationFailed,
}

impl fmt::Display for BurnOptimizerStateLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompatibilityMismatch(_) | Self::Configuration(_) | Self::Authority(_) => {
                format_authority(self, formatter)
            }
            Self::DescriptorByteCountMismatch { declared, actual } => write!(
                formatter,
                "optimizer load descriptor byte count mismatch: declared {declared}, actual {actual}"
            ),
            Self::StateExtentMismatch { expected, actual } => write!(
                formatter,
                "optimizer load state extent mismatch: expected {expected}, actual {actual}"
            ),
            Self::Artifact(error) => {
                write!(formatter, "optimizer load descriptor refused: {error}")
            }
            Self::Ledger(error) => write!(formatter, "optimizer load ledger refused: {error}"),
            Self::TensorPack(error) => {
                write!(formatter, "optimizer load TensorPack refused: {error}")
            }
            Self::ParameterCheckpoint(error) => {
                write!(
                    formatter,
                    "optimizer load parameter checkpoint refused: {error}"
                )
            }
            Self::State(error) => write!(formatter, "optimizer load state refused: {error}"),
            _ => formatter.write_str(static_message(self)),
        }
    }
}

fn format_authority(
    error: &BurnOptimizerStateLoadError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        BurnOptimizerStateLoadError::CompatibilityMismatch(field) => {
            write!(formatter, "optimizer load incompatible field: {field}")
        }
        BurnOptimizerStateLoadError::Configuration(source) => {
            write!(formatter, "optimizer load configuration refused: {source}")
        }
        BurnOptimizerStateLoadError::Authority(source) => {
            write!(formatter, "optimizer load authority refused: {source}")
        }
        _ => formatter.write_str(static_message(error)),
    }
}

impl std::error::Error for BurnOptimizerStateLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::Authority(error) => Some(error),
            Self::Artifact(error) => Some(error),
            Self::Ledger(error) => Some(error),
            Self::TensorPack(error) => Some(error),
            Self::ParameterCheckpoint(error) => Some(error),
            Self::State(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ConfigurationError> for BurnOptimizerStateLoadError {
    fn from(error: ConfigurationError) -> Self {
        Self::Configuration(error)
    }
}

impl From<BurnTrainingError> for BurnOptimizerStateLoadError {
    fn from(error: BurnTrainingError) -> Self {
        Self::Authority(error)
    }
}

impl From<OptimizerStateArtifactError> for BurnOptimizerStateLoadError {
    fn from(error: OptimizerStateArtifactError) -> Self {
        Self::Artifact(error)
    }
}

impl From<NeuronResetGenerationLedgerError> for BurnOptimizerStateLoadError {
    fn from(error: NeuronResetGenerationLedgerError) -> Self {
        Self::Ledger(error)
    }
}

impl From<TensorPackError> for BurnOptimizerStateLoadError {
    fn from(error: TensorPackError) -> Self {
        Self::TensorPack(error)
    }
}

impl From<BurnEngineStateError> for BurnOptimizerStateLoadError {
    fn from(error: BurnEngineStateError) -> Self {
        Self::ParameterCheckpoint(error)
    }
}

impl From<OptimizerStateLoadError> for BurnOptimizerStateLoadError {
    fn from(error: OptimizerStateLoadError) -> Self {
        Self::State(error)
    }
}

const fn static_message(error: &BurnOptimizerStateLoadError) -> &'static str {
    match error {
        BurnOptimizerStateLoadError::DescriptorExtentOutOfBounds => {
            "optimizer load descriptor extent is out of bounds"
        }
        BurnOptimizerStateLoadError::InvalidDescriptorSha256 => {
            "optimizer load descriptor SHA-256 is invalid"
        }
        BurnOptimizerStateLoadError::DescriptorAuthenticationFailed => {
            "optimizer load descriptor authentication failed"
        }
        BurnOptimizerStateLoadError::DescriptorMismatch => {
            "optimizer load descriptor does not match live authority and members"
        }
        BurnOptimizerStateLoadError::PayloadAuthenticationFailed => {
            "optimizer load member authentication failed"
        }
        BurnOptimizerStateLoadError::LedgerExtentOutOfBounds => {
            "optimizer load ledger extent is out of bounds"
        }
        BurnOptimizerStateLoadError::AuthorityChanged => {
            "optimizer load authority changed during private staging"
        }
        BurnOptimizerStateLoadError::AllocationFailed => {
            "optimizer load metadata allocation failed"
        }
        BurnOptimizerStateLoadError::Configuration(_)
        | BurnOptimizerStateLoadError::CompatibilityMismatch(_)
        | BurnOptimizerStateLoadError::Authority(_)
        | BurnOptimizerStateLoadError::DescriptorByteCountMismatch { .. }
        | BurnOptimizerStateLoadError::StateExtentMismatch { .. }
        | BurnOptimizerStateLoadError::Artifact(_)
        | BurnOptimizerStateLoadError::Ledger(_)
        | BurnOptimizerStateLoadError::TensorPack(_)
        | BurnOptimizerStateLoadError::ParameterCheckpoint(_)
        | BurnOptimizerStateLoadError::State(_) => "optimizer load source refusal",
    }
}
