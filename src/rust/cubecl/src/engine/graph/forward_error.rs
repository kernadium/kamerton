//! Typed refusals for atomic rust_cubecl whole-graph forward execution.

use core::fmt;

use kamerton_contracts::v1::DenseProjectionError;

use crate::{CubeClExecutionError, CubeClGraphError};

/// One refusal before a complete prediction and backward authority can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClGraphForwardError {
    /// The operation requires an explicit workload rather than a fabricated batch.
    MissingWorkload,
    /// The engine already owns one unconsumed forward authority.
    OutstandingForwardAuthority,
    /// The supplied batch identity violates the bounded ASCII grammar.
    InvalidBatchIdentity,
    /// One internal operator invocation identity violates the same closed grammar.
    InvalidInvocationIdentity,
    /// The input dimensions disagree with the initialized model.
    InputShapeMismatch {
        /// Required batch size.
        expected_batch_size: u64,
        /// Required input feature width.
        expected_input_width: u64,
        /// Supplied batch size.
        actual_batch_size: u64,
        /// Supplied input feature width.
        actual_input_width: u64,
    },
    /// A canonical parameter is absent or its immutable shape/runtime metadata is inconsistent.
    ParameterRegistryMismatch {
        /// Exact canonical parameter name requested by graph orchestration.
        canonical_name: String,
    },
    /// Privately retained tensor metadata did not match the completed graph topology.
    RetainedStateMismatch,
    /// Private forward/cache storage could not reserve its complete bounded extent.
    AllocationFailed,
    /// The shared dense-shape contract refused derived dimensions.
    DenseShape(DenseProjectionError),
    /// A dense CubeCL launch or readback refused.
    Dense(CubeClExecutionError),
    /// Another project-owned CubeCL graph stage refused.
    Graph(CubeClGraphError),
}

impl From<DenseProjectionError> for CubeClGraphForwardError {
    fn from(value: DenseProjectionError) -> Self {
        Self::DenseShape(value)
    }
}

impl From<CubeClExecutionError> for CubeClGraphForwardError {
    fn from(value: CubeClExecutionError) -> Self {
        Self::Dense(value)
    }
}

impl From<CubeClGraphError> for CubeClGraphForwardError {
    fn from(value: CubeClGraphError) -> Self {
        Self::Graph(value)
    }
}

impl fmt::Display for CubeClGraphForwardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingWorkload => formatter.write_str("forward requires workload_configuration"),
            Self::OutstandingForwardAuthority => {
                formatter.write_str("an earlier CubeCL forward authority remains unconsumed")
            }
            Self::InvalidBatchIdentity => {
                formatter.write_str("batch identity must be a validated ASCII identifier")
            }
            Self::InvalidInvocationIdentity => formatter
                .write_str("operator invocation identity must be a validated ASCII identifier"),
            Self::InputShapeMismatch {
                expected_batch_size,
                expected_input_width,
                actual_batch_size,
                actual_input_width,
            } => write!(
                formatter,
                "CubeCL graph input shape [{actual_batch_size},{actual_input_width}] differs from initialized [{expected_batch_size},{expected_input_width}]"
            ),
            Self::ParameterRegistryMismatch { canonical_name } => write!(
                formatter,
                "CubeCL parameter registry is inconsistent at {canonical_name}"
            ),
            Self::RetainedStateMismatch => {
                formatter.write_str("CubeCL retained forward state is internally inconsistent")
            }
            Self::AllocationFailed => {
                formatter.write_str("complete CubeCL forward/cache storage allocation failed")
            }
            Self::DenseShape(_) | Self::Dense(_) | Self::Graph(_) => self.format_cause(formatter),
        }
    }
}

impl CubeClGraphForwardError {
    fn format_cause(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DenseShape(error) => write!(formatter, "CubeCL graph shape refused: {error}"),
            Self::Dense(error) => write!(formatter, "CubeCL graph dense stage refused: {error}"),
            Self::Graph(error) => write!(formatter, "CubeCL graph stage refused: {error}"),
            _ => Err(fmt::Error),
        }
    }
}

impl std::error::Error for CubeClGraphForwardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DenseShape(error) => Some(error),
            Self::Dense(error) => Some(error),
            Self::Graph(error) => Some(error),
            Self::MissingWorkload
            | Self::OutstandingForwardAuthority
            | Self::InvalidBatchIdentity
            | Self::InvalidInvocationIdentity
            | Self::InputShapeMismatch { .. }
            | Self::ParameterRegistryMismatch { .. }
            | Self::RetainedStateMismatch
            | Self::AllocationFailed => None,
        }
    }
}
