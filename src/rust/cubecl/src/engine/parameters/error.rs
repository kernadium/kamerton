//! Typed refusals for atomic CubeCL parameter initialization.

use kamerton_configuration::ConfigurationError;
use kamerton_determinism::RandomInputError;

/// One failure produced before a complete rust_cubecl engine owner can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClParameterInitializationError {
    /// The configuration-owned parameter plan refused an operation.
    Configuration(ConfigurationError),
    /// A pure normal-conversion or strict-scalar operation refused.
    Random(RandomInputError),
    /// One tensor or inventory count cannot be represented by this host/runtime.
    ExtentUnrepresentable,
    /// Private host storage could not reserve the complete candidate extent.
    AllocationFailed,
    /// A generated value was nonfinite.
    NonFiniteValue,
    /// Matrix and complete-parameter plan traversal did not agree exactly.
    PlanMismatch,
    /// CubeCL rejected synchronization after every parameter upload was staged privately.
    Runtime {
        /// Runtime-provided diagnostic text.
        detail: String,
    },
}

kamerton_host_parameters::impl_engine_initialization_error_traits!(
    CubeClParameterInitializationError,
    extra_fmt: |formatter| {
        Self::Runtime { detail } => {
            write!(
                formatter,
                "CubeCL parameter upload synchronization failed: {detail}"
            )
        }
    }
);
