use core::fmt;

use kamerton_configuration::{ConfigurationError, OptimizerStateArtifactError};
use kamerton_contracts::v1::NeuronResetGenerationLedgerError;
use kamerton_tensorpack::TensorPackError;

use crate::{BurnEngineStateError, BurnOptimizerComparisonExportError, OptimizerStepError};

use super::super::BurnTrainingError;

/// One refusal before a complete rust_burn optimizer checkpoint becomes observable.
#[derive(Debug)]
pub enum BurnOptimizerStateDumpError {
    /// The retained admitted configuration no longer reproduces its canonical bytes.
    Configuration(ConfigurationError),
    /// Runner-owned configuration, generation, or parameter authority did not join.
    Authority(BurnTrainingError),
    /// Optimizer-owned state inventory did not match the live configuration and generation.
    State(OptimizerStepError),
    /// The one explicit device checkpoint transaction refused or returned invalid tensors.
    Readback(BurnOptimizerComparisonExportError),
    /// The explicit parameter checkpoint readback could not derive its canonical content identity.
    ParameterCheckpoint(BurnEngineStateError),
    /// The retained reset-continuity ledger was not canonical.
    Ledger(NeuronResetGenerationLedgerError),
    /// The shared outer descriptor refused its complete value.
    Artifact(OptimizerStateArtifactError),
    /// The shared TensorPack implementation refused the private complete reread.
    TensorPack(TensorPackError),
    /// Live authority changed while the complete checkpoint was privately staged.
    AuthorityChanged,
    /// Owned checkpoint metadata could not be represented or reserved.
    AllocationFailed,
}

impl fmt::Display for BurnOptimizerStateDumpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => {
                write!(formatter, "optimizer dump configuration refused: {error}")
            }
            Self::Authority(error) => {
                write!(formatter, "optimizer dump authority refused: {error}")
            }
            Self::State(error) => write!(formatter, "optimizer dump state refused: {error}"),
            Self::Readback(error) => write!(formatter, "optimizer dump readback refused: {error}"),
            Self::ParameterCheckpoint(error) => {
                write!(
                    formatter,
                    "optimizer dump parameter checkpoint refused: {error}"
                )
            }
            Self::Ledger(error) => write!(formatter, "optimizer dump ledger refused: {error}"),
            Self::Artifact(error) => {
                write!(formatter, "optimizer dump descriptor refused: {error}")
            }
            Self::TensorPack(error) => {
                write!(formatter, "optimizer dump TensorPack refused: {error}")
            }
            Self::AuthorityChanged | Self::AllocationFailed => {
                formatter.write_str(static_message(self))
            }
        }
    }
}

const fn static_message(error: &BurnOptimizerStateDumpError) -> &'static str {
    match error {
        BurnOptimizerStateDumpError::AuthorityChanged => "optimizer dump authority changed",
        BurnOptimizerStateDumpError::AllocationFailed => {
            "optimizer dump metadata allocation failed"
        }
        _ => "optimizer dump source refusal",
    }
}

impl std::error::Error for BurnOptimizerStateDumpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::Authority(error) => Some(error),
            Self::State(error) => Some(error),
            Self::Readback(error) => Some(error),
            Self::ParameterCheckpoint(error) => Some(error),
            Self::Ledger(error) => Some(error),
            Self::Artifact(error) => Some(error),
            Self::TensorPack(error) => Some(error),
            Self::AuthorityChanged | Self::AllocationFailed => None,
        }
    }
}

impl From<ConfigurationError> for BurnOptimizerStateDumpError {
    fn from(error: ConfigurationError) -> Self {
        Self::Configuration(error)
    }
}

impl From<BurnTrainingError> for BurnOptimizerStateDumpError {
    fn from(error: BurnTrainingError) -> Self {
        Self::Authority(error)
    }
}

impl From<OptimizerStepError> for BurnOptimizerStateDumpError {
    fn from(error: OptimizerStepError) -> Self {
        Self::State(error)
    }
}

impl From<BurnOptimizerComparisonExportError> for BurnOptimizerStateDumpError {
    fn from(error: BurnOptimizerComparisonExportError) -> Self {
        Self::Readback(error)
    }
}

impl From<BurnEngineStateError> for BurnOptimizerStateDumpError {
    fn from(error: BurnEngineStateError) -> Self {
        Self::ParameterCheckpoint(error)
    }
}

impl From<NeuronResetGenerationLedgerError> for BurnOptimizerStateDumpError {
    fn from(error: NeuronResetGenerationLedgerError) -> Self {
        Self::Ledger(error)
    }
}

impl From<OptimizerStateArtifactError> for BurnOptimizerStateDumpError {
    fn from(error: OptimizerStateArtifactError) -> Self {
        Self::Artifact(error)
    }
}

impl From<TensorPackError> for BurnOptimizerStateDumpError {
    fn from(error: TensorPackError) -> Self {
        Self::TensorPack(error)
    }
}
