//! Typed refusals for one atomic optimizer apply transaction.

use core::fmt;

use kamerton_contracts::v1::CohortFreezeSelectionError;

use crate::configuration::ConfigurationError;

use super::resident::ResidentLayoutError;

use super::{
    OptimizerGradientSourceError, OptimizerParameterUpdateError, OptimizerStateCodecError,
    OptimizerStateError, ParameterSourceError,
};

/// One refusal returned before a complete optimizer-step candidate can be adopted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStepError {
    /// Parameter inventory, values, or generation authentication failed.
    ParameterState(OptimizerStateError),
    /// Optimizer-state admission failed.
    OptimizerState(OptimizerStateCodecError),
    /// A gradient provider observation failed.
    GradientSource(OptimizerGradientSourceError),
    /// Gradient count, name, order, or shape disagrees with GRAPH-001.
    GradientInventoryMismatch,
    /// A gradient source changed after authentication.
    GradientSourceChanged,
    /// Input generations disagree, or a completed transaction reuses its source generation.
    ParameterGenerationMismatch,
    /// A freeze selection is malformed or belongs to another graph layout.
    InvalidFreezeSelection,
    /// The OPT-AGE-001 root update receipt cannot advance within unsigned 64 bits.
    UpdateCountExhausted,
    /// A required input or produced optimizer value is nonfinite.
    NonFinite(&'static str),
    /// A logical second moment or active correction left its closed domain.
    InvalidNumericDomain(&'static str),
    /// The staged parameter transaction refused a write or completion.
    ParameterTransaction,
    /// A checked extent cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private candidate allocation failed.
    AllocationFailed,
    /// A caller-supplied parallel worker executor failed or panicked before joining.
    WorkerFailure,
}

impl From<OptimizerStateError> for OptimizerStepError {
    fn from(value: OptimizerStateError) -> Self {
        Self::ParameterState(value)
    }
}

impl From<OptimizerStateCodecError> for OptimizerStepError {
    fn from(value: OptimizerStateCodecError) -> Self {
        Self::OptimizerState(value)
    }
}

impl From<ParameterSourceError> for OptimizerStepError {
    fn from(value: ParameterSourceError) -> Self {
        Self::ParameterState(value.into())
    }
}

impl From<ConfigurationError> for OptimizerStepError {
    fn from(value: ConfigurationError) -> Self {
        Self::ParameterState(value.into())
    }
}

impl From<ResidentLayoutError> for OptimizerStepError {
    fn from(value: ResidentLayoutError) -> Self {
        Self::ParameterState(value.into())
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

impl From<OptimizerGradientSourceError> for OptimizerStepError {
    fn from(value: OptimizerGradientSourceError) -> Self {
        Self::GradientSource(value)
    }
}

impl From<OptimizerParameterUpdateError> for OptimizerStepError {
    fn from(_value: OptimizerParameterUpdateError) -> Self {
        Self::ParameterTransaction
    }
}

impl fmt::Display for OptimizerStepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = fixed_message(self) {
            return formatter.write_str(message);
        }
        match self {
            Self::ParameterState(error) => write!(formatter, "parameter state refused: {error}"),
            Self::OptimizerState(error) => write!(formatter, "optimizer state refused: {error}"),
            Self::GradientSource(error) => write!(formatter, "gradient source refused: {error}"),
            Self::NonFinite(role) => write!(formatter, "nonfinite optimizer value: {role}"),
            Self::InvalidNumericDomain(role) => {
                write!(formatter, "optimizer value is outside its domain: {role}")
            }
            _ => unreachable!("fixed optimizer-step error must have a display message"),
        }
    }
}

fn fixed_message(error: &OptimizerStepError) -> Option<&'static str> {
    fixed_contract_message(error).or_else(|| fixed_runtime_message(error))
}

fn fixed_contract_message(error: &OptimizerStepError) -> Option<&'static str> {
    match error {
        OptimizerStepError::GradientInventoryMismatch => Some("gradient inventory mismatch"),
        OptimizerStepError::GradientSourceChanged => Some("gradient source changed"),
        OptimizerStepError::ParameterGenerationMismatch => {
            Some("optimizer-step parameter generations disagree")
        }
        OptimizerStepError::InvalidFreezeSelection => Some("freeze selection is invalid"),
        OptimizerStepError::UpdateCountExhausted => Some("optimizer update_count is exhausted"),
        _ => None,
    }
}

fn fixed_runtime_message(error: &OptimizerStepError) -> Option<&'static str> {
    match error {
        OptimizerStepError::ParameterTransaction => {
            Some("staged optimizer parameter transaction refused")
        }
        OptimizerStepError::ExtentUnrepresentable => {
            Some("optimizer-step extent is not representable on this target")
        }
        OptimizerStepError::AllocationFailed => Some("optimizer-step allocation failed"),
        OptimizerStepError::WorkerFailure => Some("optimizer-step parallel worker failed"),
        _ => None,
    }
}

impl std::error::Error for OptimizerStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ParameterState(error) => Some(error),
            Self::OptimizerState(error) => Some(error),
            Self::GradientSource(error) => Some(error),
            _ => None,
        }
    }
}
