//! Typed refusals for rust_burn's complete resident graph-backward operation.

use core::fmt;

use crate::BurnGraphError;

use super::super::rms_norm_training::BurnRmsNormTrainingError;

/// Failure to authenticate, execute, or publish rust_burn's complete ROCm graph reverse.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnGraphBackwardError {
    /// A ROCm route or execution-dtype prerequisite was refused before tape consumption.
    ExecutionPrerequisite {
        /// Exact prerequisite refusal.
        source: BurnRmsNormTrainingError,
    },
    /// The supplied target kind differs from the configured loss.
    TargetLossMismatch,
    /// The supplied target shape differs from the configured loss shape.
    TargetShapeMismatch {
        /// Required dimensions.
        expected: Vec<usize>,
        /// Observed dimensions.
        actual: Vec<usize>,
    },
    /// The forward result is not the engine's latest unconsumed authority.
    StaleOrMissingForwardAuthority,
    /// The privately retained graph, cache roster, or generation is inconsistent.
    RetainedStateMismatch,
    /// A required input gradient was absent from Burn's retained tape.
    MissingInputGradient,
    /// A required canonical parameter gradient was absent from Burn's retained tape.
    MissingParameterGradient {
        /// Exact canonical parameter name.
        canonical_name: String,
    },
    /// A terminal gradient's dtype differs from its declared storage dtype.
    GradientDataTypeMismatch {
        /// Exact input-gradient role or canonical parameter name.
        identity: String,
        /// Burn's observed dtype spelling.
        observed: String,
        /// Required dtype spelling.
        expected: &'static str,
    },
    /// A terminal gradient's dimensions differ from its authenticated shape.
    GradientShapeMismatch {
        /// Exact input-gradient role or canonical parameter name.
        identity: String,
        /// Required dimensions.
        expected: Vec<usize>,
        /// Observed dimensions.
        actual: Vec<usize>,
    },
    /// A fallible host allocation for result metadata failed.
    AllocationFailed,
    /// The selected Burn library projection route refused setup during lazy reverse execution.
    MatmulSetup {
        /// CubeK's first retained setup diagnostic.
        detail: String,
    },
    /// Burn refused the one synchronized backward transaction.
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
    /// A terminal tensor could not be read as its declared representation.
    BoundaryTensorRead {
        /// Exact tensor identity.
        identity: String,
        /// Burn-provided diagnostic.
        detail: String,
    },
    /// A terminal tensor returned the wrong element count.
    BoundaryElementCountMismatch {
        /// Exact tensor identity.
        identity: String,
        /// Required element count.
        expected: usize,
        /// Observed element count.
        actual: usize,
    },
    /// A terminal loss or gradient contains a nonfinite value.
    NonFiniteBoundaryValue {
        /// Exact tensor identity.
        identity: String,
        /// Zero-based canonical element index.
        index: usize,
    },
    /// A target or shared graph boundary failed validation.
    Graph {
        /// Exact graph refusal.
        source: BurnGraphError,
    },
}

impl From<BurnRmsNormTrainingError> for BurnGraphBackwardError {
    fn from(source: BurnRmsNormTrainingError) -> Self {
        Self::ExecutionPrerequisite { source }
    }
}

impl From<BurnGraphError> for BurnGraphBackwardError {
    fn from(source: BurnGraphError) -> Self {
        Self::Graph { source }
    }
}

impl fmt::Display for BurnGraphBackwardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExecutionPrerequisite { .. }
            | Self::TargetLossMismatch
            | Self::TargetShapeMismatch { .. }
            | Self::StaleOrMissingForwardAuthority
            | Self::RetainedStateMismatch
            | Self::MissingInputGradient
            | Self::MissingParameterGradient { .. } => format_preflight(self, formatter),
            Self::GradientDataTypeMismatch { .. }
            | Self::GradientShapeMismatch { .. }
            | Self::AllocationFailed => format_gradient(self, formatter),
            Self::MatmulSetup { .. }
            | Self::BoundaryTransaction { .. }
            | Self::BoundaryTensorCountMismatch { .. }
            | Self::BoundaryTensorRead { .. }
            | Self::BoundaryElementCountMismatch { .. }
            | Self::NonFiniteBoundaryValue { .. }
            | Self::Graph { .. } => format_boundary(self, formatter),
        }
    }
}

fn format_preflight(
    error: &BurnGraphBackwardError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        BurnGraphBackwardError::ExecutionPrerequisite { source } => write!(
            formatter,
            "Burn graph-backward prerequisite refused: {source}"
        ),
        BurnGraphBackwardError::TargetLossMismatch => {
            formatter.write_str("Burn graph target differs from the configured loss")
        }
        BurnGraphBackwardError::TargetShapeMismatch { expected, actual } => write!(
            formatter,
            "Burn graph target has shape {actual:?}; expected {expected:?}",
        ),
        BurnGraphBackwardError::StaleOrMissingForwardAuthority => formatter
            .write_str("Burn backward requires the latest unconsumed matching forward authority"),
        BurnGraphBackwardError::RetainedStateMismatch => {
            formatter.write_str("Burn graph-backward retained state is inconsistent")
        }
        BurnGraphBackwardError::MissingInputGradient => {
            formatter.write_str("Burn retained no complete-graph input gradient")
        }
        BurnGraphBackwardError::MissingParameterGradient { canonical_name } => {
            write!(formatter, "Burn retained no gradient for {canonical_name}")
        }
        _ => Err(fmt::Error),
    }
}

fn format_gradient(
    error: &BurnGraphBackwardError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        BurnGraphBackwardError::GradientDataTypeMismatch {
            identity,
            observed,
            expected,
        } => write!(
            formatter,
            "Burn {identity} gradient has dtype {observed}; expected {expected}",
        ),
        BurnGraphBackwardError::GradientShapeMismatch {
            identity,
            expected,
            actual,
        } => write!(
            formatter,
            "Burn {identity} gradient has shape {actual:?}; expected {expected:?}",
        ),
        BurnGraphBackwardError::AllocationFailed => {
            formatter.write_str("Burn graph-backward result allocation failed")
        }
        _ => Err(fmt::Error),
    }
}

fn format_boundary(
    error: &BurnGraphBackwardError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match error {
        BurnGraphBackwardError::MatmulSetup { detail } => write!(
            formatter,
            "Burn library projection reverse setup refused: {detail}"
        ),
        BurnGraphBackwardError::BoundaryTransaction { detail } => {
            write!(formatter, "Burn backward transaction failed: {detail}")
        }
        BurnGraphBackwardError::BoundaryTensorCountMismatch { expected, actual } => write!(
            formatter,
            "Burn backward transaction returned {actual} tensors; expected {expected}",
        ),
        BurnGraphBackwardError::BoundaryTensorRead { identity, detail } => write!(
            formatter,
            "Burn {identity} did not yield its declared typed data: {detail}",
        ),
        BurnGraphBackwardError::BoundaryElementCountMismatch {
            identity,
            expected,
            actual,
        } => write!(
            formatter,
            "Burn {identity} returned {actual} elements; expected {expected}",
        ),
        BurnGraphBackwardError::NonFiniteBoundaryValue { identity, index } => {
            write!(formatter, "Burn {identity} element {index} is nonfinite")
        }
        BurnGraphBackwardError::Graph { source } => {
            write!(formatter, "Burn graph backward refused: {source}")
        }
        _ => Err(fmt::Error),
    }
}

impl std::error::Error for BurnGraphBackwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ExecutionPrerequisite { source } => Some(source),
            Self::Graph { source } => Some(source),
            Self::TargetLossMismatch
            | Self::TargetShapeMismatch { .. }
            | Self::StaleOrMissingForwardAuthority
            | Self::RetainedStateMismatch
            | Self::MissingInputGradient
            | Self::MissingParameterGradient { .. }
            | Self::GradientDataTypeMismatch { .. }
            | Self::GradientShapeMismatch { .. }
            | Self::AllocationFailed
            | Self::MatmulSetup { .. }
            | Self::BoundaryTransaction { .. }
            | Self::BoundaryTensorCountMismatch { .. }
            | Self::BoundaryTensorRead { .. }
            | Self::BoundaryElementCountMismatch { .. }
            | Self::NonFiniteBoundaryValue { .. } => None,
        }
    }
}
