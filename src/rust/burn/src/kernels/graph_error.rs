//! Typed failures shared by the engine-local Burn graph probes.

use core::fmt;
use kamerton_contracts::v1::{ElementDataType, TensorShapeError};

#[path = "graph_error/stage.rs"]
mod stage;
#[path = "graph_error/tensor_role.rs"]
mod tensor_role;
#[cfg(test)]
#[path = "graph_error/when_identifiers_are_projected_tests.rs"]
mod when_identifiers_are_projected_tests;
pub use stage::BurnGraphStage;
pub use tensor_role::BurnGraphTensorRole;

/// Failure to validate or execute one eager Burn graph probe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnGraphError {
    /// Destination dtype is outside the frozen conversion routes.
    UnsupportedDestinationDataType {
        /// Exact rejected destination identity.
        destination: ElementDataType,
    },
    /// Source dtype is unsupported for the selected destination route.
    UnsupportedSourceDataType {
        /// Exact rejected source identity.
        source: ElementDataType,
        /// Already-admitted destination identity.
        destination: ElementDataType,
    },
    /// Rank-two matrix operands disagree on their contracted dimension.
    MatrixSharedDimensionMismatch {
        /// Left operand's trailing dimension.
        left: u64,
        /// Right operand's leading dimension.
        right: u64,
    },
    /// Matrix result dimensions cannot form a shared tensor shape.
    MatrixResultShape {
        /// Exact shared shape refusal.
        source: TensorShapeError,
    },
    /// Logits and class targets disagree on their batch dimension.
    SoftmaxBatchDimensionMismatch {
        /// Logits leading dimension.
        logits: u64,
        /// Class-index leading dimension.
        class_index: u64,
    },
    /// One class target is outside the logits output width.
    ClassIndexOutOfRange {
        /// Zero-based batch row containing the target.
        batch_index: usize,
        /// Exact rejected unsigned class index.
        class_index: u32,
        /// Admitted logits output width.
        output_width: u64,
    },
    /// A tensor shape does not have the required rank.
    InvalidRank {
        /// Tensor role whose rank was rejected.
        role: BurnGraphTensorRole,
        /// Required rank.
        expected: usize,
        /// Observed rank.
        actual: usize,
    },
    /// A shared-contract dimension cannot be represented by Burn's host shape type.
    HostDimensionOutOfRange {
        /// Tensor role containing the dimension.
        role: BurnGraphTensorRole,
        /// Exact shared-contract dimension.
        dimension: u64,
    },
    /// A shared-contract element count cannot be represented on this host.
    HostElementCountOutOfRange {
        /// Tensor role containing the count.
        role: BurnGraphTensorRole,
        /// Exact shared-contract count.
        element_count: u64,
    },
    /// Borrowed host storage does not match its semantic shape.
    ElementCountMismatch {
        /// Tensor role whose storage was rejected.
        role: BurnGraphTensorRole,
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
    /// RMSNorm epsilon is not finite and strictly positive binary32.
    InvalidRmsEpsilon {
        /// Exact rejected binary32 representation.
        value_bits: u32,
    },
    /// A retained RMSNorm statistic disagrees with the value reconstructed for Burn's tape.
    RmsInverseRootMeanSquareMismatch {
        /// Zero-based batch row containing the disagreement.
        index: usize,
        /// Exact retained binary32 representation.
        retained_bits: u32,
        /// Exact reconstructed binary32 representation.
        reconstructed_bits: u32,
    },
    /// A borrowed host tensor contains a nonfinite value.
    NonFiniteHostInput {
        /// Tensor role containing the value.
        role: BurnGraphTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// Burn tensor data could not be read as the requested typed values.
    TensorRead {
        /// Exact materialized stage being read.
        stage: BurnGraphStage,
        /// Burn-provided diagnostic.
        detail: String,
    },
    /// Burn returned an extent disagreeing with the validated shape.
    TensorElementCountMismatch {
        /// Exact materialized stage being read.
        stage: BurnGraphStage,
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
    /// An explicitly materialized graph stage contains a nonfinite value.
    NonFiniteMaterialized {
        /// Exact rejected graph stage.
        stage: BurnGraphStage,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// Burn autodiff did not retain a required gradient.
    MissingGradient {
        /// Tensor role whose gradient was absent.
        role: BurnGraphTensorRole,
    },
    /// A downloaded autodiff gradient contains a nonfinite value.
    NonFiniteGradient {
        /// Tensor role whose gradient contains the value.
        role: BurnGraphTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
}

impl fmt::Display for BurnGraphError {
    // source-exception: rules=SOURCE_FUNCTION_SIZE,SOURCE_COMPLEXITY; reason=Single exhaustive Display match covers all closed graph error variants rather than chained Option helpers with unreachable fallbacks; owner=Rust family
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDestinationDataType { destination } => write!(
                formatter,
                "Burn dtype conversion does not support {destination} as a destination"
            ),
            Self::UnsupportedSourceDataType {
                source,
                destination,
            } => write!(
                formatter,
                "Burn dtype conversion does not support {source} to {destination}"
            ),
            Self::MatrixSharedDimensionMismatch { left, right } => write!(
                formatter,
                "Burn matrix multiplication shared dimensions differ: left {left}, right {right}"
            ),
            Self::MatrixResultShape { source } => {
                write!(formatter, "Burn matrix result shape is invalid: {source}")
            }
            Self::SoftmaxBatchDimensionMismatch {
                logits,
                class_index,
            } => write!(
                formatter,
                "Burn softmax-cross-entropy batch dimensions differ: logits {logits}, class_index {class_index}"
            ),
            Self::ClassIndexOutOfRange {
                batch_index,
                class_index,
                output_width,
            } => write!(
                formatter,
                "Burn class_index[{batch_index}] is {class_index}; output width is {output_width}"
            ),
            Self::InvalidRank {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "Burn {} rank is {actual}; expected {expected}",
                role.identifier()
            ),
            Self::HostDimensionOutOfRange { role, dimension } => write!(
                formatter,
                "Burn {} dimension {dimension} does not fit this host",
                role.identifier()
            ),
            Self::HostElementCountOutOfRange {
                role,
                element_count,
            } => write!(
                formatter,
                "Burn {} element count {element_count} does not fit this host",
                role.identifier()
            ),
            Self::ElementCountMismatch {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "Burn {} has {actual} elements; expected {expected}",
                role.identifier()
            ),
            Self::InvalidRmsEpsilon { value_bits } => write!(
                formatter,
                "Burn RMSNorm epsilon bits {value_bits:08x} are not finite and positive"
            ),
            Self::RmsInverseRootMeanSquareMismatch {
                index,
                retained_bits,
                reconstructed_bits,
            } => write!(
                formatter,
                "Burn inverse_root_mean_square[{index}] retained bits {retained_bits:08x} differ from reconstructed bits {reconstructed_bits:08x}"
            ),
            Self::NonFiniteHostInput { role, index } => write!(
                formatter,
                "Burn {} host element {index} is nonfinite",
                role.identifier()
            ),
            Self::TensorRead { stage, detail } => write!(
                formatter,
                "Burn {} did not yield the requested typed data: {detail}",
                stage.identifier()
            ),
            Self::TensorElementCountMismatch {
                stage,
                expected,
                actual,
            } => write!(
                formatter,
                "Burn {} returned {actual} elements; expected {expected}",
                stage.identifier()
            ),
            Self::NonFiniteMaterialized { stage, index } => write!(
                formatter,
                "Burn {} element {index} is nonfinite",
                stage.identifier()
            ),
            Self::MissingGradient { role } => {
                write!(formatter, "Burn retained no {} gradient", role.identifier())
            }
            Self::NonFiniteGradient { role, index } => write!(
                formatter,
                "Burn {} gradient element {index} is nonfinite",
                role.identifier()
            ),
        }
    }
}

impl std::error::Error for BurnGraphError {}
