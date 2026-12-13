//! Typed refusals for one private resident optimizer-step candidate.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_contracts::v1::CohortFreezeSelectionError;
use kamerton_host_optimizer::resident::ResidentLayoutError;

use super::{OptimizerGradientSourceError, OptimizerParameterSourceError, OptimizerStateError};

/// One refusal returned before a complete optimizer-step candidate can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStepError {
    /// Configuration-owned plan construction failed.
    Configuration(ConfigurationError),
    /// Parameter inventory observation failed.
    ParameterSource(OptimizerParameterSourceError),
    /// Gradient inventory observation failed.
    GradientSource(OptimizerGradientSourceError),
    /// Existing optimizer-state structure failed authentication.
    OptimizerState(OptimizerStateError),
    /// Persisted state cannot reinterpret this field of its continuation identity.
    CompatibilityMismatch(&'static str),
    /// Parameters, gradients, state, or transaction bind different generations.
    ParameterGenerationMismatch,
    /// Parameter or gradient count, name, order, or shape differs from GRAPH-001.
    InventoryMismatch,
    /// A freeze selection is malformed or belongs to another graph layout.
    InvalidFreezeSelection,
    /// The OPT-AGE-001 root update receipt cannot advance within unsigned 64 bits.
    UpdateCountExhausted,
    /// A finite required input or named intermediate became nonfinite.
    NonFinite(&'static str),
    /// A logical moment, age, correction, or q8 representation left its closed domain.
    InvalidNumericDomain(&'static str),
    /// The protected q8 codebook payload did not authenticate.
    Q8CodebookAuthenticationFailed,
    /// A checked extent cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private candidate metadata could not be reserved.
    AllocationFailed,
    /// The runtime refused a private candidate operation.
    Runtime {
        /// Stable operation context.
        operation: &'static str,
        /// Provider-owned diagnostic detail.
        detail: String,
    },
    /// A control or result readback returned the wrong byte extent.
    ReadbackByteCountMismatch {
        /// Stable readback role.
        role: &'static str,
        /// Required byte extent.
        expected: usize,
        /// Observed byte extent.
        actual: usize,
    },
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
    fn from(value: OptimizerGradientSourceError) -> Self {
        Self::GradientSource(value)
    }
}

impl From<OptimizerStateError> for OptimizerStepError {
    fn from(value: OptimizerStateError) -> Self {
        Self::OptimizerState(value)
    }
}

impl From<ResidentLayoutError> for OptimizerStepError {
    fn from(value: ResidentLayoutError) -> Self {
        Self::OptimizerState(value.into())
    }
}

impl From<CohortFreezeSelectionError> for OptimizerStepError {
    fn from(value: CohortFreezeSelectionError) -> Self {
        match value {
            CohortFreezeSelectionError::InvalidSelection => Self::InvalidFreezeSelection,
            CohortFreezeSelectionError::AllocationFailed => Self::AllocationFailed,
        }
    }
}

impl fmt::Display for OptimizerStepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(error) => write!(formatter, "optimizer plan refused: {error}"),
            Self::ParameterSource(error) => write!(formatter, "parameter source refused: {error}"),
            Self::GradientSource(error) => write!(formatter, "gradient source refused: {error}"),
            Self::OptimizerState(error) => write!(formatter, "optimizer state refused: {error}"),
            Self::NonFinite(role) => write!(formatter, "nonfinite optimizer value: {role}"),
            Self::CompatibilityMismatch(role) | Self::InvalidNumericDomain(role) => {
                write!(formatter, "{}{role}", field_prefix(self))
            }
            Self::Runtime { operation, detail } => {
                write!(formatter, "optimizer runtime {operation} failed: {detail}")
            }
            Self::ReadbackByteCountMismatch {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "optimizer {role} readback has {actual} bytes; expected {expected}"
            ),
            error => formatter.write_str(fixed_message(error)),
        }
    }
}

const fn field_prefix(error: &OptimizerStepError) -> &'static str {
    match error {
        OptimizerStepError::CompatibilityMismatch(_) => "optimizer-state compatibility differs at ",
        OptimizerStepError::InvalidNumericDomain(_) => "optimizer value is outside its domain: ",
        _ => "",
    }
}

fn fixed_message(error: &OptimizerStepError) -> &'static str {
    match error {
        OptimizerStepError::ParameterGenerationMismatch => {
            "optimizer-step parameter generations disagree"
        }
        OptimizerStepError::InventoryMismatch => "optimizer-step inventory mismatch",
        OptimizerStepError::InvalidFreezeSelection => "freeze selection is invalid",
        OptimizerStepError::UpdateCountExhausted => "optimizer update_count is exhausted",
        OptimizerStepError::Q8CodebookAuthenticationFailed => {
            "complete OPT-STATE-001 q8 codebook payload authentication failed"
        }
        OptimizerStepError::ExtentUnrepresentable => {
            "optimizer-step extent is not representable on this target"
        }
        OptimizerStepError::AllocationFailed => {
            "complete optimizer-step candidate allocation failed"
        }
        _ => "optimizer-step refusal has contextual detail",
    }
}

impl std::error::Error for OptimizerStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),
            Self::ParameterSource(error) => Some(error),
            Self::GradientSource(error) => Some(error),
            Self::OptimizerState(error) => Some(error),
            _ => None,
        }
    }
}
