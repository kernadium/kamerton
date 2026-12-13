//! Typed refusals for one atomic optimizer reset transaction.

use core::fmt;

use crate::configuration::ConfigurationError;
use kamerton_contracts::v1::OptimizerStateWireLexicalError;

use super::{
    OptimizerParameterUpdateError, OptimizerStateCodecError, OptimizerStateError,
    ParameterSourceError,
};

/// One refusal returned before a complete reset candidate can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerResetError {
    /// One external identity or frozen decision binding is invalid.
    InvalidAuthority(&'static str),
    /// Current parameter authentication refused the transaction.
    ParameterState(OptimizerStateError),
    /// Current or candidate optimizer state refused the transaction.
    OptimizerState(OptimizerStateCodecError),
    /// The selection is empty, unordered, duplicated, or outside GRAPH-001.
    InvalidSelection,
    /// A selected coordinate already reached the complete PRNG-001 generation ceiling.
    GenerationExhausted,
    /// The reset-material provider refused its consumer-owned request.
    MaterialProvider,
    /// Provider material disagrees with its request, metadata, extent, digest, or numeric domain.
    InvalidMaterial(&'static str),
    /// The staged parameter transaction refused a write or completion.
    ParameterTransaction,
    /// A completed reset did not produce one new authenticated parameter generation.
    ParameterGenerationUnchanged,
    /// A checked extent cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private candidate allocation failed.
    AllocationFailed,
}

impl From<OptimizerStateError> for OptimizerResetError {
    fn from(value: OptimizerStateError) -> Self {
        Self::ParameterState(value)
    }
}

impl From<OptimizerStateCodecError> for OptimizerResetError {
    fn from(value: OptimizerStateCodecError) -> Self {
        Self::OptimizerState(value)
    }
}

impl From<OptimizerStateWireLexicalError> for OptimizerResetError {
    fn from(_value: OptimizerStateWireLexicalError) -> Self {
        Self::OptimizerState(OptimizerStateCodecError::InvalidDescriptor)
    }
}

impl From<kamerton_contracts::v1::NeuronResetGenerationLedgerError> for OptimizerResetError {
    fn from(value: kamerton_contracts::v1::NeuronResetGenerationLedgerError) -> Self {
        Self::OptimizerState(value.into())
    }
}

impl From<ParameterSourceError> for OptimizerResetError {
    fn from(value: ParameterSourceError) -> Self {
        Self::ParameterState(value.into())
    }
}

impl From<ConfigurationError> for OptimizerResetError {
    fn from(value: ConfigurationError) -> Self {
        Self::ParameterState(value.into())
    }
}

crate::impl_reset_failure_conversion!(OptimizerResetError);

impl From<OptimizerParameterUpdateError> for OptimizerResetError {
    fn from(_value: OptimizerParameterUpdateError) -> Self {
        Self::ParameterTransaction
    }
}

impl fmt::Display for OptimizerResetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = fixed_message(self) {
            return formatter.write_str(message);
        }
        match self {
            Self::InvalidAuthority(role) => write!(formatter, "invalid reset authority: {role}"),
            Self::ParameterState(error) => write!(formatter, "parameter state refused: {error}"),
            Self::OptimizerState(error) => write!(formatter, "optimizer state refused: {error}"),
            Self::InvalidMaterial(role) => write!(formatter, "invalid reset material: {role}"),
            _ => unreachable!("fixed reset error must have a display message"),
        }
    }
}

fn fixed_message(error: &OptimizerResetError) -> Option<&'static str> {
    match error {
        OptimizerResetError::InvalidSelection => Some("reset selection is invalid"),
        OptimizerResetError::GenerationExhausted => {
            Some("reset generation exceeds the PRNG-001 domain")
        }
        OptimizerResetError::MaterialProvider => Some("reset material provider refused"),
        OptimizerResetError::ParameterTransaction => {
            Some("staged parameter reset transaction refused")
        }
        OptimizerResetError::ParameterGenerationUnchanged => {
            Some("reset did not advance the parameter generation")
        }
        OptimizerResetError::ExtentUnrepresentable => {
            Some("reset extent is not representable on this target")
        }
        OptimizerResetError::AllocationFailed => Some("reset candidate allocation failed"),
        _ => None,
    }
}

impl std::error::Error for OptimizerResetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ParameterState(error) => Some(error),
            Self::OptimizerState(error) => Some(error),
            _ => None,
        }
    }
}
