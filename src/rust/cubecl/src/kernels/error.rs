//! Typed failures at the CubeCL host/runtime boundary.

use core::fmt;

use kamerton_contracts::v1::DenseTensorRole;

/// Failure to prepare, dispatch, synchronize, or read one CubeCL operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClExecutionError {
    /// A host input contains a nonfinite value.
    NonFiniteHostInput {
        /// Tensor role containing the value.
        role: DenseTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// The stored projection contains a nonfinite value.
    NonFiniteProjection {
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// The stored final result contains a nonfinite value.
    NonFiniteResult {
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// One contract-owned tensor dimension cannot be represented by this host runtime.
    HostDimensionOutOfRange {
        /// Tensor role containing the unrepresentable dimension.
        role: DenseTensorRole,
        /// Exact contract-owned dimension.
        dimension: u64,
    },
    /// The output extent cannot be represented by CubeCL's three-dimensional launch grid.
    DispatchGridOutOfRange {
        /// Exact result element count.
        element_count: u64,
    },
    /// CubeCL did not expose native binary32 storage to the selected runtime.
    NativeBinary32Unavailable,
    /// CubeCL rejected a runtime operation after host validation succeeded.
    Runtime {
        /// Stable operation name.
        operation: &'static str,
        /// Runtime-provided bounded diagnostic.
        detail: String,
    },
    /// Synchronized readback returned a different byte extent than the fresh output allocation.
    ReadbackByteCountMismatch {
        /// Stable readback operation name.
        operation: &'static str,
        /// Required output byte count.
        expected: usize,
        /// Observed readback byte count.
        actual: usize,
    },
}

impl fmt::Display for CubeClExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteHostInput { role, index } => write!(
                formatter,
                "dense {} host input element {index} is nonfinite",
                role.identifier()
            ),
            Self::NonFiniteProjection { index } => {
                write!(formatter, "dense projection element {index} is nonfinite")
            }
            Self::NonFiniteResult { index } => {
                write!(formatter, "dense result element {index} is nonfinite")
            }
            Self::HostDimensionOutOfRange { role, dimension } => write!(
                formatter,
                "dense {} dimension {dimension} does not fit this host",
                role.identifier()
            ),
            Self::DispatchGridOutOfRange { element_count } => write!(
                formatter,
                "dense result extent {element_count} exceeds the CubeCL launch grid"
            ),
            Self::NativeBinary32Unavailable => {
                formatter.write_str("CubeCL runtime does not expose native fp32 storage")
            }
            Self::Runtime { operation, detail } => {
                write!(formatter, "CubeCL {operation} failed: {detail}")
            }
            Self::ReadbackByteCountMismatch {
                operation,
                expected,
                actual,
            } => write!(
                formatter,
                "CubeCL {operation} returned {actual} bytes; expected {expected}"
            ),
        }
    }
}

impl std::error::Error for CubeClExecutionError {}
