//! Typed refusals for atomic rust_cubecl whole-graph backward execution.

use core::fmt;

use kamerton_contracts::v1::DenseProjectionError;

use crate::{CubeClExecutionError, CubeClGraphError};

/// One refusal before a complete loss and gradient generation can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClGraphBackwardError {
    /// The target kind differs from the initialized configuration's loss identity.
    TargetLossMismatch,
    /// The MSE target shape differs from the exact retained prediction shape.
    TargetShapeMismatch,
    /// No exact most-recent forward authority matches this result, generation, and batch.
    StaleOrMissingForwardAuthority,
    /// Privately retained tensors or cache records disagree with the completed graph topology.
    RetainedStateMismatch,
    /// A canonical parameter is absent or its immutable shape/runtime metadata is inconsistent.
    ParameterRegistryMismatch {
        /// Exact canonical parameter name requested by graph reversal.
        canonical_name: String,
    },
    /// The completed gradient inventory differs from the canonical parameter inventory.
    GradientInventoryMismatch,
    /// Private backward/result storage could not reserve its complete bounded extent.
    AllocationFailed,
    /// The shared dense-shape contract refused derived dimensions.
    DenseShape(DenseProjectionError),
    /// A dense CubeCL launch or readback refused.
    Dense(CubeClExecutionError),
    /// Another project-owned CubeCL graph stage refused.
    Graph(CubeClGraphError),
}

impl CubeClGraphBackwardError {
    const fn fixed_message(&self) -> Option<&'static str> {
        match self {
            Self::TargetLossMismatch => {
                Some("target kind differs from the configured CubeCL graph loss")
            }
            Self::TargetShapeMismatch => {
                Some("MSE target shape differs from the CubeCL prediction shape")
            }
            Self::StaleOrMissingForwardAuthority => Some(
                "no matching unconsumed CubeCL forward authority exists for this backward call",
            ),
            Self::RetainedStateMismatch => {
                Some("CubeCL retained backward state is internally inconsistent")
            }
            Self::GradientInventoryMismatch => {
                Some("CubeCL gradient inventory differs from the parameter inventory")
            }
            Self::AllocationFailed => {
                Some("complete CubeCL backward/result storage allocation failed")
            }
            Self::ParameterRegistryMismatch { .. }
            | Self::DenseShape(_)
            | Self::Dense(_)
            | Self::Graph(_) => None,
        }
    }
}

impl From<DenseProjectionError> for CubeClGraphBackwardError {
    fn from(value: DenseProjectionError) -> Self {
        Self::DenseShape(value)
    }
}

impl From<CubeClExecutionError> for CubeClGraphBackwardError {
    fn from(value: CubeClExecutionError) -> Self {
        Self::Dense(value)
    }
}

impl From<CubeClGraphError> for CubeClGraphBackwardError {
    fn from(value: CubeClGraphError) -> Self {
        Self::Graph(value)
    }
}

impl fmt::Display for CubeClGraphBackwardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetLossMismatch
            | Self::TargetShapeMismatch
            | Self::StaleOrMissingForwardAuthority
            | Self::RetainedStateMismatch
            | Self::GradientInventoryMismatch
            | Self::AllocationFailed => {
                formatter.write_str(self.fixed_message().unwrap_or_default())
            }
            Self::ParameterRegistryMismatch { canonical_name } => write!(
                formatter,
                "CubeCL parameter registry is inconsistent at {canonical_name}"
            ),
            Self::DenseShape(error) => write!(formatter, "CubeCL graph shape refused: {error}"),
            Self::Dense(error) => write!(formatter, "CubeCL graph dense stage refused: {error}"),
            Self::Graph(error) => write!(formatter, "CubeCL graph stage refused: {error}"),
        }
    }
}

impl std::error::Error for CubeClGraphBackwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DenseShape(error) => Some(error),
            Self::Dense(error) => Some(error),
            Self::Graph(error) => Some(error),
            Self::TargetLossMismatch
            | Self::TargetShapeMismatch
            | Self::StaleOrMissingForwardAuthority
            | Self::RetainedStateMismatch
            | Self::ParameterRegistryMismatch { .. }
            | Self::GradientInventoryMismatch
            | Self::AllocationFailed => None,
        }
    }
}
