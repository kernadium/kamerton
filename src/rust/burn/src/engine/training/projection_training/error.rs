//! Typed refusals for the resident first-block projection training segment.

use core::fmt;

use kamerton_contracts::v1::TensorShapeError;

use crate::BurnGraphError;

use super::super::error::BurnParameterLookupError;
use super::super::rms_norm_training::BurnRmsNormTrainingError;

/// Failure to execute rust_burn's resident first-block projection training segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnProjectionTrainingError {
    /// A shared ROCm, dtype, or model-dimension prerequisite was refused.
    RmsNormPrerequisite {
        /// Exact prerequisite refusal.
        source: BurnRmsNormTrainingError,
    },
    /// The positive intermediate width cannot be represented by Burn's host shape API.
    IntermediateDimensionUnrepresentable {
        /// Exact validated intermediate width.
        intermediate_width: i32,
    },
    /// A validated projection tensor size overflowed Burn's host shape API.
    ProjectionElementCountOverflow {
        /// Exact validated batch size.
        batch_size: i32,
        /// Exact validated intermediate width.
        intermediate_width: i32,
    },
    /// A validated projection-weight size overflowed Burn's host shape API.
    WeightElementCountOverflow {
        /// Exact validated intermediate width.
        intermediate_width: i32,
        /// Exact validated model width.
        model_width: i32,
    },
    /// The selected physical ROCm device does not support bfloat16 arithmetic.
    BFloat16Unavailable,
    /// A required first-block parameter failed lookup or validation.
    Parameter {
        /// Exact parameter-lookup refusal.
        source: BurnParameterLookupError,
    },
    /// The selected Burn library projection route refused a resource-dependent setup after lazy execution.
    MatmulSetup {
        /// CubeK's retained setup diagnostic.
        detail: String,
    },
    /// Burn refused the one synchronized public-boundary transaction.
    BoundaryTransaction {
        /// Burn-provided execution diagnostic.
        detail: String,
    },
    /// Burn returned the wrong number of public-boundary tensors.
    BoundaryTensorCountMismatch {
        /// Required result count.
        expected: usize,
        /// Observed result count.
        actual: usize,
    },
    /// The projection dimensions could not form the shared result shape.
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

impl From<BurnRmsNormTrainingError> for BurnProjectionTrainingError {
    fn from(source: BurnRmsNormTrainingError) -> Self {
        Self::RmsNormPrerequisite { source }
    }
}

impl From<BurnParameterLookupError> for BurnProjectionTrainingError {
    fn from(source: BurnParameterLookupError) -> Self {
        Self::Parameter { source }
    }
}

impl From<BurnGraphError> for BurnProjectionTrainingError {
    fn from(source: BurnGraphError) -> Self {
        Self::Graph { source }
    }
}

impl fmt::Display for BurnProjectionTrainingError {
    // source-exception: rules=SOURCE_COMPLEXITY; reason=Single exhaustive Display match covers all closed error variants rather than chained Option helpers with unreachable fallbacks; owner=Rust family
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RmsNormPrerequisite { source } => {
                write!(formatter, "Burn projection prerequisite refused: {source}")
            }
            Self::IntermediateDimensionUnrepresentable { intermediate_width } => write!(
                formatter,
                "Burn intermediate width {intermediate_width} does not fit the host tensor API"
            ),
            Self::ProjectionElementCountOverflow {
                batch_size,
                intermediate_width,
            } => write!(
                formatter,
                "Burn projection element count [{batch_size},{intermediate_width}] overflows the host tensor API"
            ),
            Self::WeightElementCountOverflow {
                intermediate_width,
                model_width,
            } => write!(
                formatter,
                "Burn projection-weight element count [{intermediate_width},{model_width}] overflows the host tensor API"
            ),
            Self::BFloat16Unavailable => {
                formatter.write_str("the selected Burn ROCm device does not support bfloat16")
            }
            Self::Parameter { source } => source.fmt(formatter),
            Self::MatmulSetup { detail } => {
                write!(formatter, "Burn library projection setup refused: {detail}")
            }
            Self::BoundaryTransaction { detail } => {
                write!(
                    formatter,
                    "Burn projection boundary transaction failed: {detail}"
                )
            }
            Self::BoundaryTensorCountMismatch { expected, actual } => write!(
                formatter,
                "Burn projection boundary returned {actual} tensors; expected {expected}"
            ),
            Self::ResultShape { source } => {
                write!(
                    formatter,
                    "Burn projection result shape is invalid: {source}"
                )
            }
            Self::Graph { source } => write!(formatter, "Burn projection graph refused: {source}"),
        }
    }
}

impl std::error::Error for BurnProjectionTrainingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RmsNormPrerequisite { source } => Some(source),
            Self::Parameter { source } => Some(source),
            Self::ResultShape { source } => Some(source),
            Self::Graph { source } => Some(source),
            Self::IntermediateDimensionUnrepresentable { .. }
            | Self::ProjectionElementCountOverflow { .. }
            | Self::WeightElementCountOverflow { .. }
            | Self::BFloat16Unavailable
            | Self::MatmulSetup { .. }
            | Self::BoundaryTransaction { .. }
            | Self::BoundaryTensorCountMismatch { .. } => None,
        }
    }
}
