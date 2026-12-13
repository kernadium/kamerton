//! Typed refusals for one complete rust_burn resident optimizer step.

use core::fmt;

use kamerton_configuration::ConfigurationError;

use super::{
    OptimizerGradientSourceError, OptimizerParameterSourceError, OptimizerStateAllocationError,
};

/// One refusal before a complete parameter-and-optimizer-state candidate is observable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStepError {
    /// The admitted configuration could not reproduce its authenticated bytes.
    Configuration(ConfigurationError),
    /// The configuration is graph-only and has no optimizer record.
    MissingOptimizerConfiguration,
    /// The parameter observation port refused.
    ParameterSource(OptimizerParameterSourceError),
    /// The resident gradient observation port refused.
    GradientSource,
    /// The allocation/runtime adapter refused.
    Allocation(OptimizerStateAllocationError),
    /// Parameter, gradient, state, or cohort metadata differs from the canonical plan.
    InventoryMismatch,
    /// The request-local complete cohort selection is invalid or belongs to another model.
    InvalidFreezeSelection,
    /// A configuration, generation, or batch identity is malformed.
    InvalidAuthorityIdentity,
    /// Configuration, parameter, gradient, state, or adapter authorities do not join.
    AuthorityMismatch,
    /// The root update receipt cannot be incremented.
    UpdateCountExhausted,
    /// A count, dimension, offset, or allocation extent is not representable.
    ExtentUnrepresentable,
    /// Private candidate metadata could not be reserved.
    AllocationFailed,
    /// A protected q8 codebook failed complete-payload authentication.
    Q8CodebookAuthenticationFailed,
    /// A resident state value is outside its closed numeric domain.
    InvalidNumericDomain(&'static str),
    /// A mandatory resident loss, gradient, or optimizer result is NaN or infinity.
    NonFiniteStepValue,
    /// A canonical finite flag is false and the independent count receipt is malformed.
    NonFiniteStepReceipt(&'static str),
    /// A device operation or terminal synchronization failed.
    Runtime {
        /// Stable operation context.
        operation: &'static str,
        /// Provider detail retained for diagnosis.
        detail: String,
    },
    /// A bounded scalar receipt had an unexpected dtype, count, or value.
    InvalidDeviceReceipt(&'static str),
}

impl From<ConfigurationError> for OptimizerStepError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<OptimizerParameterSourceError> for OptimizerStepError {
    fn from(value: OptimizerParameterSourceError) -> Self {
        Self::ParameterSource(value)
    }
}

impl From<OptimizerGradientSourceError> for OptimizerStepError {
    fn from(_value: OptimizerGradientSourceError) -> Self {
        Self::GradientSource
    }
}

impl From<OptimizerStateAllocationError> for OptimizerStepError {
    fn from(value: OptimizerStateAllocationError) -> Self {
        Self::Allocation(value)
    }
}

impl fmt::Display for OptimizerStepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => write!(formatter, "configuration refused: {error}"),
            Self::ParameterSource(error) => write!(formatter, "parameter source refused: {error}"),
            Self::Allocation(error) => write!(formatter, "optimizer adapter refused: {error}"),
            Self::Runtime { operation, detail } => {
                write!(formatter, "optimizer {operation} failed: {detail}")
            }
            Self::InvalidNumericDomain(role) => {
                write!(formatter, "invalid optimizer numeric domain: {role}")
            }
            Self::NonFiniteStepReceipt(role) => {
                write!(
                    formatter,
                    "nonfinite optimizer step value; invalid device receipt: {role}"
                )
            }
            Self::InvalidDeviceReceipt(role) => {
                write!(formatter, "invalid optimizer device receipt: {role}")
            }
            Self::GradientSource
            | Self::InvalidFreezeSelection
            | Self::NonFiniteStepValue
            | Self::MissingOptimizerConfiguration
            | Self::InventoryMismatch
            | Self::InvalidAuthorityIdentity
            | Self::AuthorityMismatch
            | Self::UpdateCountExhausted
            | Self::ExtentUnrepresentable
            | Self::AllocationFailed
            | Self::Q8CodebookAuthenticationFailed => formatter.write_str(self.fixed_message()),
        }
    }
}

impl OptimizerStepError {
    fn fixed_message(&self) -> &'static str {
        match self {
            Self::MissingOptimizerConfiguration => {
                "optimizer step requires an optimizer configuration"
            }
            Self::InventoryMismatch => "optimizer step inventory mismatch",
            Self::InvalidAuthorityIdentity => "optimizer step authority identity is malformed",
            Self::AuthorityMismatch => "optimizer step authority does not join",
            Self::UpdateCountExhausted => "optimizer update_count is exhausted",
            Self::ExtentUnrepresentable => "optimizer step extent is not representable",
            Self::AllocationFailed => "optimizer step metadata allocation failed",
            Self::Q8CodebookAuthenticationFailed => "optimizer q8 codebook authentication failed",
            _ => self.domain_message(),
        }
    }

    fn domain_message(&self) -> &'static str {
        match self {
            Self::GradientSource => "gradient source refused",
            Self::InvalidFreezeSelection => "optimizer freeze selection is invalid",
            Self::NonFiniteStepValue => "nonfinite optimizer step value",
            _ => "optimizer step refused",
        }
    }
}

impl std::error::Error for OptimizerStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::ParameterSource(error) => Some(error),
            Self::Allocation(error) => Some(error),
            Self::MissingOptimizerConfiguration
            | Self::GradientSource
            | Self::InventoryMismatch
            | Self::InvalidFreezeSelection
            | Self::InvalidAuthorityIdentity
            | Self::AuthorityMismatch
            | Self::UpdateCountExhausted
            | Self::ExtentUnrepresentable
            | Self::AllocationFailed
            | Self::Q8CodebookAuthenticationFailed
            | Self::InvalidNumericDomain(_)
            | Self::NonFiniteStepValue
            | Self::NonFiniteStepReceipt(_)
            | Self::Runtime { .. }
            | Self::InvalidDeviceReceipt(_) => None,
        }
    }
}
