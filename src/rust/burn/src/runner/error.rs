//! Typed refusals for rust_burn runner-owned resident training composition.

use core::fmt;

use crate::{
    BurnGraphBackwardError, BurnOptimizerAdapterError, OptimizerResetError, OptimizerStateError,
    OptimizerStepError,
};

/// One refusal before a complete rust_burn training candidate is adopted.
#[derive(Debug)]
pub enum BurnTrainingError {
    /// The engine and admitted configuration are not the same authenticated owner.
    ConfigurationMismatch,
    /// The admitted configuration has no optimizer configuration.
    MissingOptimizerConfiguration,
    /// The supplied initialization-event identity is not canonical lowercase SHA-256.
    InvalidInitializationEventIdentity,
    /// Fresh optimizer-state construction refused.
    OptimizerState {
        /// Exact optimizer-state refusal.
        source: OptimizerStateError,
    },
    /// The consumer-owned Burn runtime adapter refused its engine binding.
    OptimizerAdapter {
        /// Exact adapter refusal.
        source: BurnOptimizerAdapterError,
    },
    /// Complete graph reverse or its bounded loss receipt refused.
    Backward {
        /// Exact graph-backward refusal.
        source: BurnGraphBackwardError,
    },
    /// Resident optimizer execution or its bounded receipts refused.
    OptimizerStep {
        /// Exact optimizer-step refusal.
        source: OptimizerStepError,
    },
    /// Resident optimizer reset planning or execution refused.
    OptimizerReset {
        /// Exact optimizer-reset refusal.
        source: OptimizerResetError,
    },
    /// A candidate was prepared from a parameter generation that is no longer live.
    StaleCandidate,
    /// Candidate configuration, batch, inventory, or optimizer metadata is inconsistent.
    CandidateMismatch,
    /// Candidate tensors belong to a different Burn hardware identity.
    CandidateDeviceMismatch,
    /// The candidate was prepared from an optimizer-state snapshot that is no longer live.
    CandidateOptimizerStateMismatch,
    /// Candidate parameters and optimizer state name different next generations.
    CandidateGenerationMismatch,
    /// Candidate ledger, reset event, or optimizer variant does not join the live authority.
    CandidateResetEvidenceMismatch,
    /// Fallible runner-owned identity storage could not be reserved.
    AllocationFailed,
}

impl From<OptimizerStateError> for BurnTrainingError {
    fn from(source: OptimizerStateError) -> Self {
        Self::OptimizerState { source }
    }
}

impl From<BurnOptimizerAdapterError> for BurnTrainingError {
    fn from(source: BurnOptimizerAdapterError) -> Self {
        Self::OptimizerAdapter { source }
    }
}

impl From<BurnGraphBackwardError> for BurnTrainingError {
    fn from(source: BurnGraphBackwardError) -> Self {
        Self::Backward { source }
    }
}

impl From<OptimizerStepError> for BurnTrainingError {
    fn from(source: OptimizerStepError) -> Self {
        Self::OptimizerStep { source }
    }
}

impl From<OptimizerResetError> for BurnTrainingError {
    fn from(source: OptimizerResetError) -> Self {
        Self::OptimizerReset { source }
    }
}

impl fmt::Display for BurnTrainingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Self::OptimizerState { source } = self {
            return write!(
                formatter,
                "Burn training optimizer-state creation refused: {source}"
            );
        }
        if let Self::OptimizerAdapter { source } = self {
            return write!(formatter, "Burn training adapter binding refused: {source}");
        }
        if let Self::Backward { source } = self {
            return write!(formatter, "Burn training graph reverse refused: {source}");
        }
        if let Self::OptimizerStep { source } = self {
            return write!(formatter, "Burn training optimizer step refused: {source}");
        }
        if let Self::OptimizerReset { source } = self {
            return write!(formatter, "Burn training optimizer reset refused: {source}");
        }
        formatter.write_str(self.static_message())
    }
}

impl BurnTrainingError {
    fn static_message(&self) -> &'static str {
        match self {
            Self::ConfigurationMismatch => "Burn training configuration does not own this engine",
            Self::MissingOptimizerConfiguration => {
                "Burn training requires an optimizer configuration"
            }
            Self::InvalidInitializationEventIdentity => {
                "Burn training requires a canonical initialization-event identity"
            }
            Self::AllocationFailed => "Burn training identity allocation failed",
            _ => self.candidate_message(),
        }
    }

    fn candidate_message(&self) -> &'static str {
        match self {
            Self::StaleCandidate => "Burn training candidate source generation is stale",
            Self::CandidateMismatch => "Burn training candidate metadata is inconsistent",
            Self::CandidateDeviceMismatch => {
                "Burn training candidate belongs to a different device"
            }
            Self::CandidateOptimizerStateMismatch => {
                "Burn training candidate source optimizer state is stale"
            }
            Self::CandidateGenerationMismatch => {
                "Burn training candidate parameters and optimizer state do not join"
            }
            Self::CandidateResetEvidenceMismatch => {
                "Burn training reset candidate evidence does not join"
            }
            Self::OptimizerState { .. }
            | Self::OptimizerAdapter { .. }
            | Self::Backward { .. }
            | Self::OptimizerStep { .. }
            | Self::OptimizerReset { .. }
            | Self::ConfigurationMismatch
            | Self::MissingOptimizerConfiguration
            | Self::InvalidInitializationEventIdentity
            | Self::AllocationFailed => "Burn training source refusal",
        }
    }
}

impl std::error::Error for BurnTrainingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OptimizerState { source } => Some(source),
            Self::OptimizerAdapter { source } => Some(source),
            Self::Backward { source } => Some(source),
            Self::OptimizerStep { source } => Some(source),
            Self::OptimizerReset { source } => Some(source),
            Self::ConfigurationMismatch
            | Self::MissingOptimizerConfiguration
            | Self::InvalidInitializationEventIdentity
            | Self::StaleCandidate
            | Self::CandidateMismatch
            | Self::CandidateDeviceMismatch
            | Self::CandidateOptimizerStateMismatch
            | Self::CandidateGenerationMismatch
            | Self::CandidateResetEvidenceMismatch
            | Self::AllocationFailed => None,
        }
    }
}
