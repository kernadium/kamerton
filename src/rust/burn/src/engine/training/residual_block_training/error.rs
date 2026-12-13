//! Typed refusals for rust_burn's resident first residual-block training segment.

use core::fmt;

use kamerton_contracts::v1::TensorShapeError;

use crate::BurnGraphError;

use super::super::projection_training::BurnProjectionTrainingError;

/// Failure to execute rust_burn's resident first residual-block training segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnResidualBlockTrainingError {
    /// The shared RMSNorm/projection graph refused its input or generation.
    ProjectionPrerequisite {
        /// Exact shared projection refusal.
        source: BurnProjectionTrainingError,
    },
    /// Burn refused the one synchronized terminal-boundary transaction.
    BoundaryTransaction {
        /// Burn-provided execution diagnostic.
        detail: String,
    },
    /// Burn returned the wrong number of terminal tensors.
    BoundaryTensorCountMismatch {
        /// Required result count.
        expected: usize,
        /// Observed result count.
        actual: usize,
    },
    /// The residual dimensions could not form the shared result shape.
    ResultShape {
        /// Exact shared-contract refusal.
        source: TensorShapeError,
    },
    /// A shared graph-boundary validation or materialization failed.
    Graph {
        /// Exact graph refusal.
        source: BurnGraphError,
    },
}

impl From<BurnProjectionTrainingError> for BurnResidualBlockTrainingError {
    fn from(source: BurnProjectionTrainingError) -> Self {
        Self::ProjectionPrerequisite { source }
    }
}

impl From<BurnGraphError> for BurnResidualBlockTrainingError {
    fn from(source: BurnGraphError) -> Self {
        Self::Graph { source }
    }
}

impl fmt::Display for BurnResidualBlockTrainingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProjectionPrerequisite { source } => {
                write!(
                    formatter,
                    "Burn residual-block prerequisite refused: {source}"
                )
            }
            Self::BoundaryTransaction { detail } => write!(
                formatter,
                "Burn residual-block boundary transaction failed: {detail}"
            ),
            Self::BoundaryTensorCountMismatch { expected, actual } => write!(
                formatter,
                "Burn residual-block boundary returned {actual} tensors; expected {expected}"
            ),
            Self::ResultShape { source } => {
                write!(
                    formatter,
                    "Burn residual-block result shape is invalid: {source}"
                )
            }
            Self::Graph { source } => write!(formatter, "Burn residual-block refused: {source}"),
        }
    }
}

impl std::error::Error for BurnResidualBlockTrainingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ProjectionPrerequisite { source } => Some(source),
            Self::ResultShape { source } => Some(source),
            Self::Graph { source } => Some(source),
            Self::BoundaryTransaction { .. } | Self::BoundaryTensorCountMismatch { .. } => None,
        }
    }
}
