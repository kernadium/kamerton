//! Typed refusals for runner-owned rust_cubecl training-state adoption.

use core::fmt;

use crate::optimizer::{OptimizerResetError, OptimizerStateLoadError, OptimizerStepError};

/// One refusal before a complete runner training-state candidate is adopted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClTrainingAdoptionError {
    /// The admitted model differs from the initialized engine model.
    ConfigurationMismatch,
    /// The admitted configuration carries no optimizer values.
    MissingOptimizerConfiguration,
    /// The resident optimizer variant differs from the admitted optimizer variant.
    OptimizerVariantMismatch,
    /// Parameter and optimizer-state generation identities disagree.
    CandidateGenerationMismatch,
    /// Reset-event generation, ledger, or optimizer bindings disagree with the candidate.
    CandidateEvidenceMismatch,
    /// Another complete candidate has already displaced this candidate's source epoch.
    StaleCandidate,
    /// Canonical reset-continuity encoding refused before initial state publication.
    Continuity(OptimizerStateLoadError),
    /// Private resident optimizer-step construction refused.
    OptimizerStep(OptimizerStepError),
    /// Private resident reset construction refused.
    OptimizerReset(OptimizerResetError),
}

impl From<OptimizerStateLoadError> for CubeClTrainingAdoptionError {
    fn from(value: OptimizerStateLoadError) -> Self {
        Self::Continuity(value)
    }
}

impl From<OptimizerStepError> for CubeClTrainingAdoptionError {
    fn from(value: OptimizerStepError) -> Self {
        Self::OptimizerStep(value)
    }
}

impl From<OptimizerResetError> for CubeClTrainingAdoptionError {
    fn from(value: OptimizerResetError) -> Self {
        Self::OptimizerReset(value)
    }
}

impl fmt::Display for CubeClTrainingAdoptionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigurationMismatch => formatter
                .write_str("training-state configuration differs from the initialized engine"),
            Self::MissingOptimizerConfiguration => {
                formatter.write_str("training state requires an admitted optimizer configuration")
            }
            Self::OptimizerVariantMismatch => formatter
                .write_str("training-state optimizer variant differs from the configuration"),
            Self::CandidateGenerationMismatch => formatter.write_str(
                "training-state candidate parameters and optimizer state disagree on generation",
            ),
            Self::CandidateEvidenceMismatch => formatter.write_str(
                "training-state reset candidate evidence disagrees with its live source",
            ),
            Self::StaleCandidate => formatter
                .write_str("training-state candidate was built from a displaced adoption epoch"),
            Self::Continuity(error) => write!(formatter, "training continuity refused: {error}"),
            Self::OptimizerStep(error) => write!(formatter, "optimizer step refused: {error}"),
            Self::OptimizerReset(error) => write!(formatter, "optimizer reset refused: {error}"),
        }
    }
}

impl std::error::Error for CubeClTrainingAdoptionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Continuity(error) => Some(error),
            Self::OptimizerStep(error) => Some(error),
            Self::OptimizerReset(error) => Some(error),
            Self::ConfigurationMismatch
            | Self::MissingOptimizerConfiguration
            | Self::OptimizerVariantMismatch
            | Self::CandidateGenerationMismatch
            | Self::CandidateEvidenceMismatch
            | Self::StaleCandidate => None,
        }
    }
}
