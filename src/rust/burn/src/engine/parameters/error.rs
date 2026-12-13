//! Typed refusals for atomic rust_burn host parameter initialization.

use kamerton_configuration::ConfigurationError;
use kamerton_determinism::RandomInputError;

/// One refusal produced before a complete Burn parameter registry can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnParameterInitializationError {
    /// The explicit HIP compiler inputs failed admission before device construction.
    RuntimeCompilationInputs {
        /// Exact selected-input refusal, not a relabelled arbitrary implementation panic.
        detail: String,
    },
    /// The requested backend has no explicitly selected compiled implementation.
    UnsupportedRuntimeRoute,
    /// The configuration-owned parameter plan refused an operation.
    Configuration(ConfigurationError),
    /// A shared strict normal-conversion operation refused.
    Random(RandomInputError),
    /// One tensor or inventory count cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private host or registry storage could not be reserved.
    AllocationFailed,
    /// A generated value was nonfinite.
    NonFiniteValue,
    /// Matrix and complete-parameter plan traversal did not agree exactly.
    PlanMismatch,
}

kamerton_host_parameters::impl_engine_initialization_error_traits!(
    BurnParameterInitializationError,
    extra_fmt: |formatter| {
        Self::RuntimeCompilationInputs { detail } => {
            write!(formatter, "Burn HIP compile inputs refused: {detail}")
        }
        Self::UnsupportedRuntimeRoute => {
            formatter.write_str("Burn runtime route is not compiled or selected")
        }
    }
);

/// Failure to look up or validate an initialized Burn master parameter tensor.
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnParameterLookupError {
    /// A required canonical parameter is absent.
    Unavailable {
        /// Exact canonical parameter name.
        canonical_name: String,
    },
    /// A required canonical parameter has the wrong tensor rank.
    RankMismatch {
        /// Exact canonical parameter name.
        canonical_name: String,
    },
    /// A required canonical parameter does not retain an fp32 master tensor.
    DataTypeMismatch {
        /// Exact canonical parameter name.
        canonical_name: String,
        /// Burn's observed dtype spelling.
        observed: String,
    },
    /// A required canonical parameter disagrees with the authenticated shape plan.
    ShapeMismatch {
        /// Exact canonical parameter name.
        canonical_name: String,
        /// Required host dimensions.
        expected: Vec<usize>,
        /// Observed host dimensions.
        actual: Vec<usize>,
    },
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
impl core::fmt::Display for BurnParameterLookupError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unavailable { canonical_name } => {
                write!(formatter, "Burn parameter {canonical_name} is unavailable")
            }
            Self::RankMismatch { canonical_name } => write!(
                formatter,
                "Burn parameter {canonical_name} does not have the required tensor rank"
            ),
            Self::DataTypeMismatch {
                canonical_name,
                observed,
            } => write!(
                formatter,
                "Burn parameter {canonical_name} has dtype {observed}; expected fp32"
            ),
            Self::ShapeMismatch {
                canonical_name,
                expected,
                actual,
            } => write!(
                formatter,
                "Burn parameter {canonical_name} has shape {actual:?}; expected {expected:?}"
            ),
        }
    }
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
impl std::error::Error for BurnParameterLookupError {}
