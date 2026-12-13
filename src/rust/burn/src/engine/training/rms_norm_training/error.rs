//! Typed refusals for the resident selected-runtime RMSNorm training segment.

use core::fmt;

use kamerton_configuration::NumericDataType;
use kamerton_contracts::v1::TensorShapeError;

use crate::BurnGraphError;

/// Failure to execute rust_burn's resident RMSNorm training segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnRmsNormTrainingError {
    /// Batch execution requires an explicitly admitted workload configuration.
    MissingWorkload,
    /// The supplied engine has no admitted selected-runtime graph route.
    WrongRuntimeRoute,
    /// The authenticated execution tuple is not the segment's exact mixed-precision route.
    ExecutionDataTypeMismatch {
        /// Authenticated master-parameter dtype.
        master: NumericDataType,
        /// Authenticated compute dtype.
        compute: NumericDataType,
        /// Authenticated accumulation dtype.
        accumulation: NumericDataType,
        /// Authenticated graph-storage dtype.
        storage: NumericDataType,
    },
    /// The selected physical ROCm device does not support bfloat16 arithmetic.
    BFloat16Unavailable,
    /// A validated model dimension cannot be represented by the host tensor API.
    ModelDimensionUnrepresentable {
        /// Exact positive batch dimension.
        batch_size: i32,
        /// Exact positive model-width dimension.
        model_width: i32,
    },
    /// The validated batch and model-width product exceeds the host tensor API.
    ModelElementCountOverflow {
        /// Exact positive batch dimension.
        batch_size: i32,
        /// Exact positive model-width dimension.
        model_width: i32,
    },
    /// The initialized generation lacks the required first-block scale.
    ParameterUnavailable {
        /// Exact canonical parameter name.
        canonical_name: &'static str,
    },
    /// The required scale exists but does not carry rank-one storage.
    ParameterRankMismatch {
        /// Exact canonical parameter name.
        canonical_name: &'static str,
    },
    /// The required scale does not retain an fp32 master tensor.
    ParameterDataTypeMismatch {
        /// Exact canonical parameter name.
        canonical_name: &'static str,
        /// Burn's observed dtype spelling.
        observed: String,
    },
    /// Burn refused the single synchronized public-boundary transaction.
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
    /// The model dimensions could not form the result's shared shape.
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

impl From<BurnGraphError> for BurnRmsNormTrainingError {
    fn from(source: BurnGraphError) -> Self {
        Self::Graph { source }
    }
}

impl fmt::Display for BurnRmsNormTrainingError {
    // source-exception: rules=SOURCE_COMPLEXITY; reason=Single exhaustive Display match covers all closed error variants rather than chained Option helpers with unreachable fallbacks; owner=Rust family
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingWorkload => {
                formatter.write_str("batch execution requires workload_configuration")
            }
            Self::WrongRuntimeRoute => {
                formatter.write_str("Burn RMSNorm training requires the selected runtime route")
            }
            Self::ExecutionDataTypeMismatch {
                master,
                compute,
                accumulation,
                storage,
            } => write!(
                formatter,
                "Burn RMSNorm training requires fp32/bf16/fp32/bf16 master/compute/accumulation/storage, observed {master:?}/{compute:?}/{accumulation:?}/{storage:?}"
            ),
            Self::BFloat16Unavailable => {
                formatter.write_str("the selected Burn ROCm device does not support bfloat16")
            }
            Self::ModelDimensionUnrepresentable {
                batch_size,
                model_width,
            } => write!(
                formatter,
                "Burn model dimensions [{batch_size},{model_width}] do not fit the host tensor API"
            ),
            Self::ModelElementCountOverflow {
                batch_size,
                model_width,
            } => write!(
                formatter,
                "Burn model element count [{batch_size},{model_width}] overflows the host tensor API"
            ),
            Self::ParameterUnavailable { canonical_name } => {
                write!(formatter, "Burn parameter {canonical_name} is unavailable")
            }
            Self::ParameterRankMismatch { canonical_name } => write!(
                formatter,
                "Burn parameter {canonical_name} does not have rank-one storage"
            ),
            Self::ParameterDataTypeMismatch {
                canonical_name,
                observed,
            } => write!(
                formatter,
                "Burn parameter {canonical_name} has dtype {observed}; expected fp32"
            ),
            Self::BoundaryTransaction { detail } => {
                write!(
                    formatter,
                    "Burn RMSNorm boundary transaction failed: {detail}"
                )
            }
            Self::BoundaryTensorCountMismatch { expected, actual } => write!(
                formatter,
                "Burn RMSNorm boundary returned {actual} tensors; expected {expected}"
            ),
            Self::ResultShape { source } => {
                write!(formatter, "Burn RMSNorm result shape is invalid: {source}")
            }
            Self::Graph { source } => write!(formatter, "Burn RMSNorm graph refused: {source}"),
        }
    }
}

impl std::error::Error for BurnRmsNormTrainingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ResultShape { source } => Some(source),
            Self::Graph { source } => Some(source),
            Self::MissingWorkload
            | Self::WrongRuntimeRoute
            | Self::ExecutionDataTypeMismatch { .. }
            | Self::BFloat16Unavailable
            | Self::ModelDimensionUnrepresentable { .. }
            | Self::ModelElementCountOverflow { .. }
            | Self::ParameterUnavailable { .. }
            | Self::ParameterRankMismatch { .. }
            | Self::ParameterDataTypeMismatch { .. }
            | Self::BoundaryTransaction { .. }
            | Self::BoundaryTensorCountMismatch { .. } => None,
        }
    }
}
