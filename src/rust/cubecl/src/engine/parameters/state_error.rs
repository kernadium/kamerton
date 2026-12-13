//! Typed refusals for atomic rust_cubecl checkpoint projection and adoption.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_tensorpack::TensorPackError;

use super::CubeClParameterInitializationError;

/// One typed refusal from an rust_cubecl engine-owned parameter-state projection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClEngineStateError {
    /// The supplied byte slice does not have its declared complete extent.
    ArtifactByteCountMismatch {
        /// Byte count declared by the artifact identity.
        declared: u64,
        /// Byte count observed at the load boundary.
        actual: u64,
    },
    /// The configuration-owned parameter plan refused materialization.
    Configuration(ConfigurationError),
    /// A complete state extent or budget overflowed its checked integer domain.
    ResourceBudgetOverflow,
    /// Current or decoded parameters disagree with the configuration-owned inventory.
    ParameterInventoryMismatch,
    /// A decoded parameter could not become finite privately owned rust_cubecl storage.
    ParameterMaterialization(CubeClParameterInitializationError),
    /// Decoded parameter bytes do not reproduce the content fingerprint the artifact declares
    /// beside its generation.
    ParameterGenerationMismatch,
    /// A device parameter readback had a different byte extent than its declared shape.
    ReadbackByteCountMismatch {
        /// Canonical parameter name at the explicit checkpoint boundary.
        canonical_name: String,
        /// Required byte count from shape and binary32 storage.
        expected: usize,
        /// Byte count returned by the runtime.
        actual: usize,
    },
    /// An explicitly materialized checkpoint parameter contained a nonfinite binary32 value.
    NonFiniteMaterialized {
        /// Canonical parameter name containing the value.
        canonical_name: String,
        /// Zero-based row-major element index.
        index: usize,
    },
    /// The CubeCL runtime refused checkpoint readback or candidate synchronization.
    Runtime {
        /// Fixed checkpoint phase that was refused.
        operation: &'static str,
        /// Runtime-provided diagnostic text.
        detail: String,
    },
    /// The shared TensorPack codec refused authentication or canonical bytes.
    TensorPack(TensorPackError),
}

kamerton_host_parameters::impl_engine_state_error_traits!(
    CubeClEngineStateError,
    init_error: CubeClParameterInitializationError
);

impl fmt::Display for CubeClEngineStateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArtifactByteCountMismatch { declared, actual } => write!(
                formatter,
                "rust_cubecl engine-state byte count is {actual}; artifact declares {declared}"
            ),
            Self::Configuration(error) => {
                write!(formatter, "rust_cubecl engine-state plan refused: {error}")
            }
            Self::ParameterMaterialization(error) => write!(
                formatter,
                "rust_cubecl engine-state parameter materialization refused: {error}"
            ),
            Self::TensorPack(error) => {
                write!(
                    formatter,
                    "rust_cubecl engine-state TensorPack refused: {error}"
                )
            }
            Self::ResourceBudgetOverflow
            | Self::ParameterInventoryMismatch
            | Self::ParameterGenerationMismatch => formatter.write_str(self.static_message()),
            Self::ReadbackByteCountMismatch { .. }
            | Self::NonFiniteMaterialized { .. }
            | Self::Runtime { .. } => self.fmt_readback(formatter),
        }
    }
}

impl CubeClEngineStateError {
    const fn static_message(&self) -> &'static str {
        match self {
            Self::ResourceBudgetOverflow => "rust_cubecl engine-state resource budget overflowed",
            Self::ParameterInventoryMismatch => {
                "rust_cubecl engine-state parameter inventory disagrees with its configuration-owned plan"
            }
            Self::ParameterGenerationMismatch => {
                "rust_cubecl engine-state bytes do not match the declared parameter fingerprint"
            }
            _ => "",
        }
    }

    fn fmt_readback(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadbackByteCountMismatch {
                canonical_name,
                expected,
                actual,
            } => write!(
                formatter,
                "rust_cubecl checkpoint readback for {canonical_name} has {actual} bytes; expected {expected}"
            ),
            Self::NonFiniteMaterialized {
                canonical_name,
                index,
            } => write!(
                formatter,
                "rust_cubecl checkpoint readback for {canonical_name} is nonfinite at element {index}"
            ),
            Self::Runtime { operation, detail } => {
                write!(
                    formatter,
                    "rust_cubecl checkpoint {operation} failed: {detail}"
                )
            }
            _ => Ok(()),
        }
    }
}
