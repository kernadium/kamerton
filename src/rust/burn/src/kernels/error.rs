//! Typed failures at the Burn dense-autodiff boundary.

use core::fmt;

use kamerton_contracts::v1::{DenseProjectionError, DenseTensorRole};

/// Failure to validate or execute one eager CPU dense-autodiff request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnDenseError {
    /// The shared shape contract cannot represent the requested result on this host.
    DenseContract {
        /// Exact shared-contract failure.
        source: DenseProjectionError,
    },
    /// The borrowed result-gradient extent does not match the shared result shape.
    ResultGradientElementCountMismatch {
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
    /// A borrowed dense-forward input contains a nonfinite value.
    NonFiniteHostInput {
        /// Tensor role containing the value.
        role: DenseTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// The borrowed result gradient contains a nonfinite value.
    NonFiniteResultGradient {
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// A shared-contract dimension cannot be represented by Burn's host shape type.
    HostDimensionOutOfRange {
        /// Tensor role containing the dimension.
        role: DenseTensorRole,
        /// Exact shared-contract dimension.
        dimension: u64,
    },
    /// Burn returned tensor data that could not be read as binary32 values.
    TensorRead {
        /// Stable operation or tensor name.
        stage: &'static str,
        /// Burn-provided bounded diagnostic.
        detail: String,
    },
    /// Burn returned a tensor extent that disagrees with the validated shared shape.
    TensorElementCountMismatch {
        /// Stable operation or tensor name.
        stage: &'static str,
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
    /// The materialized projection contains a nonfinite value.
    NonFiniteProjection {
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// The materialized bias-bearing result contains a nonfinite value.
    NonFiniteResult {
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// The scalar objective used to seed autodiff contains a nonfinite value.
    NonFiniteObjective,
    /// Burn autodiff did not retain a required leaf gradient.
    MissingGradient {
        /// Dense tensor role whose gradient was absent.
        role: DenseTensorRole,
    },
    /// A downloaded autodiff gradient contains a nonfinite value.
    NonFiniteGradient {
        /// Dense tensor role whose gradient contains the value.
        role: DenseTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
}

impl fmt::Display for BurnDenseError {
    // source-exception: rules=SOURCE_COMPLEXITY; reason=Single exhaustive Display match covers all closed dense error variants rather than chained Option helpers with unreachable fallbacks; owner=Rust family
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DenseContract { source } => write!(formatter, "dense contract failed: {source}"),
            Self::ResultGradientElementCountMismatch { expected, actual } => write!(
                formatter,
                "dense result gradient has {actual} elements; expected {expected}"
            ),
            Self::NonFiniteHostInput { role, index } => write!(
                formatter,
                "dense {} host input element {index} is nonfinite",
                role.identifier()
            ),
            Self::NonFiniteResultGradient { index } => {
                write!(
                    formatter,
                    "dense result gradient element {index} is nonfinite"
                )
            }
            Self::HostDimensionOutOfRange { role, dimension } => write!(
                formatter,
                "dense {} dimension {dimension} does not fit this Burn host",
                role.identifier()
            ),
            Self::TensorRead { stage, detail } => {
                write!(formatter, "Burn {stage} did not yield fp32 data: {detail}")
            }
            Self::TensorElementCountMismatch {
                stage,
                expected,
                actual,
            } => write!(
                formatter,
                "Burn {stage} returned {actual} elements; expected {expected}"
            ),
            Self::NonFiniteProjection { index } => {
                write!(formatter, "dense projection element {index} is nonfinite")
            }
            Self::NonFiniteResult { index } => {
                write!(formatter, "dense result element {index} is nonfinite")
            }
            Self::NonFiniteObjective => {
                formatter.write_str("dense autodiff objective is nonfinite")
            }
            Self::MissingGradient { role } => {
                write!(
                    formatter,
                    "Burn retained no dense {} gradient",
                    role.identifier()
                )
            }
            Self::NonFiniteGradient { role, index } => write!(
                formatter,
                "dense {} gradient element {index} is nonfinite",
                role.identifier()
            ),
        }
    }
}

impl std::error::Error for BurnDenseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DenseContract { source } => Some(source),
            _other => None,
        }
    }
}
