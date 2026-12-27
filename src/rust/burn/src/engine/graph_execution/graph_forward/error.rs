//! Typed refusals for rust_burn's complete resident graph-forward operation.

use core::fmt;

use kamerton_contracts::v1::TensorShapeError;

use crate::BurnGraphError;

use super::super::error::BurnParameterLookupError;
use super::super::rms_norm_training::BurnRmsNormTrainingError;

/// Failure to execute rust_burn's complete resident graph forward operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnGraphForwardError {
    /// A ROCm route, dtype, or model-dimension prerequisite was refused.
    ExecutionPrerequisite {
        /// Exact prerequisite refusal.
        source: BurnRmsNormTrainingError,
    },
    /// The supplied batch identity is outside the bounded execution-identifier grammar.
    InvalidBatchIdentity,
    /// The input shape disagrees with the authenticated model configuration.
    InputShapeMismatch {
        /// Required `[batch,input_width]` dimensions.
        expected: [usize; 2],
        /// Observed rank-two dimensions.
        actual: [usize; 2],
    },
    /// A required canonical parameter failed lookup or validation.
    Parameter {
        /// Exact parameter-lookup refusal.
        source: BurnParameterLookupError,
    },
    /// A fallible host allocation for retained graph authority failed.
    AllocationFailed,
    /// The selected Burn library projection route refused setup during lazy execution.
    MatmulSetup {
        /// CubeK's retained setup diagnostic.
        detail: String,
    },
    /// Burn refused the one synchronized prediction transaction.
    BoundaryTransaction {
        /// Burn-provided execution diagnostic.
        detail: String,
    },
    /// Burn returned the wrong number of prediction tensors.
    BoundaryTensorCountMismatch {
        /// Required result count.
        expected: usize,
        /// Observed result count.
        actual: usize,
    },
    /// The configured prediction dimensions could not form a shared tensor shape.
    ResultShape {
        /// Exact shared-contract refusal.
        source: TensorShapeError,
    },
    /// A graph input, the statistics of a row or the materialized prediction failed validation.
    Graph {
        /// Exact graph refusal.
        source: BurnGraphError,
    },
    /// The existing prediction-only loss boundary refused without publishing a forward result.
    Loss {
        /// Exact typed loss refusal; preserve nonfinite classification across the caller boundary.
        source: super::super::BurnGraphBackwardError,
    },
    /// The privately retained generation, batch, parameter, or prediction state disagreed.
    RetainedStateMismatch,
}

impl From<BurnRmsNormTrainingError> for BurnGraphForwardError {
    fn from(source: BurnRmsNormTrainingError) -> Self {
        Self::ExecutionPrerequisite { source }
    }
}

impl From<BurnParameterLookupError> for BurnGraphForwardError {
    fn from(source: BurnParameterLookupError) -> Self {
        Self::Parameter { source }
    }
}

impl From<BurnGraphError> for BurnGraphForwardError {
    fn from(source: BurnGraphError) -> Self {
        Self::Graph { source }
    }
}

impl fmt::Display for BurnGraphForwardError {
    // source-exception: rules=SOURCE_COMPLEXITY; reason=Single exhaustive Display match covers all closed error variants rather than chained Option helpers with unreachable fallbacks; owner=Rust family
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExecutionPrerequisite { source } => {
                write!(
                    formatter,
                    "Burn graph-forward prerequisite refused: {source}"
                )
            }
            Self::InvalidBatchIdentity => {
                formatter.write_str("batch identity must be a validated ASCII identifier")
            }
            Self::InputShapeMismatch { expected, actual } => write!(
                formatter,
                "Burn graph input has shape {actual:?}; expected {expected:?}"
            ),
            Self::Parameter { source } => source.fmt(formatter),
            Self::AllocationFailed => {
                formatter.write_str("Burn graph-forward retained-state allocation failed")
            }
            Self::MatmulSetup { detail } => {
                write!(formatter, "Burn library projection setup refused: {detail}")
            }
            Self::BoundaryTransaction { detail } => {
                write!(formatter, "Burn prediction transaction failed: {detail}")
            }
            Self::BoundaryTensorCountMismatch { expected, actual } => write!(
                formatter,
                "Burn prediction transaction returned {actual} tensors; expected {expected}"
            ),
            Self::ResultShape { source } => {
                write!(formatter, "Burn prediction shape is invalid: {source}")
            }
            Self::Graph { source } => write!(formatter, "Burn graph forward refused: {source}"),
            Self::Loss { source } => write!(formatter, "Burn forward loss refused: {source}"),
            Self::RetainedStateMismatch => {
                formatter.write_str("Burn graph-forward retained state is inconsistent")
            }
        }
    }
}

impl std::error::Error for BurnGraphForwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ExecutionPrerequisite { source } => Some(source),
            Self::Parameter { source } => Some(source),
            Self::ResultShape { source } => Some(source),
            Self::Graph { source } => Some(source),
            Self::Loss { source } => Some(source),
            Self::InvalidBatchIdentity
            | Self::InputShapeMismatch { .. }
            | Self::AllocationFailed
            | Self::MatmulSetup { .. }
            | Self::BoundaryTransaction { .. }
            | Self::BoundaryTensorCountMismatch { .. }
            | Self::RetainedStateMismatch => None,
        }
    }
}
