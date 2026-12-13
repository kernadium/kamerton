//! Typed refusals for rust_burn parameter-checkpoint projection and adoption.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_tensorpack::TensorPackError;

use super::BurnParameterInitializationError;

/// One typed refusal from an rust_burn engine-owned parameter-state projection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BurnEngineStateError {
    /// The supplied byte slice does not have its declared complete extent.
    ArtifactByteCountMismatch {
        /// Byte count declared by the checkpoint artifact.
        declared: u64,
        /// Byte count observed at the load boundary.
        actual: u64,
    },
    /// The configuration-owned parameter plan refused materialization.
    Configuration(ConfigurationError),
    /// A complete state extent or resource budget overflowed its checked integer domain.
    ResourceBudgetOverflow,
    /// The live or reread parameters disagree with the configuration-owned inventory.
    ParameterInventoryMismatch,
    /// Private checkpoint materialization could not allocate complete storage.
    ParameterMaterialization(BurnParameterInitializationError),
    /// The decoded bytes do not reproduce the declared checkpoint parameter fingerprint.
    ParameterGenerationMismatch,
    /// A checkpoint tensor's device dtype or shape disagreed with its registry descriptor.
    InvalidDeviceTensor {
        /// Canonical parameter name at the explicit checkpoint boundary.
        canonical_name: String,
    },
    /// An explicitly materialized parameter contained a nonfinite binary32 value.
    NonFiniteMaterialized {
        /// Canonical parameter name containing the value.
        canonical_name: String,
        /// Zero-based row-major element index.
        index: usize,
    },
    /// Burn refused the single checkpoint transaction.
    Runtime {
        /// Runtime-provided diagnostic text.
        detail: String,
    },
    /// The shared TensorPack codec refused encoding or the authenticated full reread.
    TensorPack(TensorPackError),
}

kamerton_host_parameters::impl_engine_state_error_traits!(
    BurnEngineStateError,
    init_error: BurnParameterInitializationError
);

impl fmt::Display for BurnEngineStateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArtifactByteCountMismatch { declared, actual } => write!(
                formatter,
                "rust_burn engine-state byte count is {actual}; artifact declares {declared}"
            ),
            Self::Configuration(error) => {
                write!(formatter, "rust_burn engine-state plan refused: {error}")
            }
            Self::ParameterMaterialization(error) => write!(
                formatter,
                "rust_burn engine-state parameter materialization refused: {error}"
            ),
            Self::TensorPack(error) => {
                write!(
                    formatter,
                    "rust_burn engine-state TensorPack refused: {error}"
                )
            }
            Self::ResourceBudgetOverflow
            | Self::ParameterInventoryMismatch
            | Self::ParameterGenerationMismatch => formatter.write_str(self.static_message()),
            Self::InvalidDeviceTensor { .. }
            | Self::NonFiniteMaterialized { .. }
            | Self::Runtime { .. } => self.fmt_checkpoint(formatter),
        }
    }
}

impl BurnEngineStateError {
    const fn static_message(&self) -> &'static str {
        match self {
            Self::ResourceBudgetOverflow => "rust_burn engine-state resource budget overflowed",
            Self::ParameterInventoryMismatch => {
                "rust_burn engine-state parameter inventory disagrees with its configuration-owned plan"
            }
            Self::ParameterGenerationMismatch => {
                "rust_burn engine-state bytes do not match the checkpoint parameter fingerprint"
            }
            _ => "",
        }
    }

    fn fmt_checkpoint(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDeviceTensor { canonical_name } => write!(
                formatter,
                "rust_burn checkpoint readback for {canonical_name} has an invalid dtype or shape"
            ),
            Self::NonFiniteMaterialized {
                canonical_name,
                index,
            } => write!(
                formatter,
                "rust_burn checkpoint readback for {canonical_name} is nonfinite at element {index}"
            ),
            Self::Runtime { detail } => {
                write!(
                    formatter,
                    "rust_burn checkpoint transaction failed: {detail}"
                )
            }
            _ => Ok(()),
        }
    }
}
