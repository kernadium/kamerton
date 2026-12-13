//! Typed refusals for authenticated optimizer-state persistence.

use core::fmt;

use kamerton_contracts::v1::{NeuronResetGenerationLedgerError, OptimizerStateWireLexicalError};
use kamerton_tensorpack::TensorPackError;

use crate::configuration::ConfigurationError;

use super::OptimizerStateError;

/// One refusal produced before a complete optimizer-state value or artifact can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateCodecError {
    /// Fresh-state authority authentication refused the operation.
    State(OptimizerStateError),
    /// The shared TensorPack codec refused the operation.
    TensorPack(TensorPackError),
    /// A configuration identity is not canonical lowercase SHA-256.
    InvalidConfigurationSha256,
    /// An outer descriptor identity is not canonical lowercase SHA-256.
    InvalidDescriptorSha256,
    /// The descriptor extent disagrees with its operation authority.
    DescriptorByteCountMismatch {
        /// The authenticated byte count.
        declared: u64,
        /// The observed byte count.
        actual: u64,
    },
    /// The state member extent disagrees with the descriptor.
    StateTensorPackByteCountMismatch {
        /// The descriptor-owned byte count.
        declared: u64,
        /// The observed byte count.
        actual: u64,
    },
    /// The ledger member extent disagrees with the descriptor.
    NeuronResetLedgerByteCountMismatch {
        /// The descriptor-owned byte count.
        declared: u64,
        /// The observed byte count.
        actual: u64,
    },
    /// The complete descriptor digest does not authenticate.
    DescriptorAuthenticationFailed,
    /// The complete generation-ledger digest does not authenticate.
    NeuronResetLedgerAuthenticationFailed,
    /// The descriptor is not the closed canonical v1 wire form.
    InvalidDescriptor,
    /// The ledger is not the closed canonical v1 wire form.
    InvalidNeuronResetLedger,
    /// A saved reset event is not the closed canonical v1 encoding.
    InvalidResetEvent,
    /// A saved reset event's declared extent or digest does not authenticate.
    ResetEventAuthenticationFailed,
    /// A whole-byte member is empty or exceeds its adapter bound.
    PayloadExtentOutOfBounds,
    /// The ledger exceeds its exact configuration-derived bound.
    NeuronResetLedgerResourceBound,
    /// The valid stored projection differs from the independently derived target.
    CompatibilityMismatch(&'static str),
    /// The ordinary training initialization record does not authenticate the ledger root.
    InitializationLineageMismatch,
    /// The state or artifact carries a different optimizer variant.
    OptimizerVariantMismatch,
    /// The state or artifact carries a different parameter generation.
    ParameterGenerationMismatch,
    /// The exact state record inventory does not match its plan and variant.
    StateInventoryMismatch,
    /// A state moment representation does not match its plan-derived storage rule.
    StateRepresentationMismatch,
    /// A persisted state binary32 value is nonfinite.
    NonFiniteStateValue,
    /// A finite state value violates its closed semantic domain.
    InvalidStateValue,
    /// The complete q8 codebook payloads did not authenticate.
    Q8CodebookAuthenticationFailed,
    /// A complete state extent or resource budget overflowed.
    ResourceBudgetOverflow,
    /// Private candidate storage could not be reserved completely.
    AllocationFailed,
}

impl From<OptimizerStateError> for OptimizerStateCodecError {
    fn from(value: OptimizerStateError) -> Self {
        Self::State(value)
    }
}

impl From<ConfigurationError> for OptimizerStateCodecError {
    fn from(value: ConfigurationError) -> Self {
        Self::State(value.into())
    }
}

impl From<TensorPackError> for OptimizerStateCodecError {
    fn from(value: TensorPackError) -> Self {
        Self::TensorPack(value)
    }
}

impl From<OptimizerStateWireLexicalError> for OptimizerStateCodecError {
    fn from(_value: OptimizerStateWireLexicalError) -> Self {
        Self::InvalidDescriptor
    }
}

impl From<NeuronResetGenerationLedgerError> for OptimizerStateCodecError {
    fn from(value: NeuronResetGenerationLedgerError) -> Self {
        match value {
            NeuronResetGenerationLedgerError::InvalidLedger => Self::InvalidNeuronResetLedger,
            NeuronResetGenerationLedgerError::ExtentOverflow => Self::ResourceBudgetOverflow,
            NeuronResetGenerationLedgerError::AllocationFailed => Self::AllocationFailed,
        }
    }
}

impl fmt::Display for OptimizerStateCodecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => write!(formatter, "optimizer-state authority refused: {error}"),
            Self::TensorPack(error) => {
                write!(formatter, "optimizer-state TensorPack refused: {error}")
            }
            Self::DescriptorByteCountMismatch { declared, actual } => write!(
                formatter,
                "optimizer-state descriptor byte count is {actual}; authority declares {declared}"
            ),
            Self::StateTensorPackByteCountMismatch { declared, actual } => write!(
                formatter,
                "state TensorPack byte count is {actual}; descriptor declares {declared}"
            ),
            Self::NeuronResetLedgerByteCountMismatch { declared, actual } => write!(
                formatter,
                "neuron reset ledger byte count is {actual}; descriptor declares {declared}"
            ),
            Self::InvalidConfigurationSha256
            | Self::InvalidDescriptorSha256
            | Self::OptimizerVariantMismatch
            | Self::CompatibilityMismatch(_)
            | Self::InitializationLineageMismatch
            | Self::ParameterGenerationMismatch => format_authority_error(self, formatter),
            Self::DescriptorAuthenticationFailed
            | Self::NeuronResetLedgerAuthenticationFailed
            | Self::InvalidDescriptor
            | Self::InvalidNeuronResetLedger
            | Self::InvalidResetEvent
            | Self::ResetEventAuthenticationFailed
            | Self::PayloadExtentOutOfBounds
            | Self::NeuronResetLedgerResourceBound => format_persistence_error(self, formatter),
            _ => format_state_error(self, formatter),
        }
    }
}

impl std::error::Error for OptimizerStateCodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::TensorPack(error) => Some(error),
            _ => None,
        }
    }
}

fn format_authority_error(
    error: &OptimizerStateCodecError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        OptimizerStateCodecError::CompatibilityMismatch(field) => {
            return write!(formatter, "optimizer-state compatibility mismatch: {field}");
        }
        OptimizerStateCodecError::InitializationLineageMismatch => {
            "ordinary initialization record does not authenticate optimizer-state lineage"
        }
        OptimizerStateCodecError::InvalidConfigurationSha256 => {
            "configuration identity must be lowercase SHA-256"
        }
        OptimizerStateCodecError::InvalidDescriptorSha256 => {
            "optimizer-state descriptor identity must be lowercase SHA-256"
        }
        OptimizerStateCodecError::OptimizerVariantMismatch => {
            "persisted optimizer state variant mismatch"
        }
        OptimizerStateCodecError::ParameterGenerationMismatch => {
            "persisted optimizer state parameter generation mismatch"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn format_state_error(
    error: &OptimizerStateCodecError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        OptimizerStateCodecError::StateInventoryMismatch => {
            "optimizer-state record inventory is incomplete or unexpected"
        }
        OptimizerStateCodecError::StateRepresentationMismatch => {
            "optimizer-state moment representation disagrees with its plan"
        }
        OptimizerStateCodecError::NonFiniteStateValue => {
            "optimizer state contains a nonfinite binary32 value"
        }
        OptimizerStateCodecError::InvalidStateValue => {
            "optimizer state contains a value outside its closed domain"
        }
        OptimizerStateCodecError::Q8CodebookAuthenticationFailed => {
            "complete OPT-STATE-001 q8 codebook payload authentication failed"
        }
        OptimizerStateCodecError::ResourceBudgetOverflow => {
            "optimizer-state resource budget overflowed"
        }
        OptimizerStateCodecError::AllocationFailed => {
            "complete optimizer-state candidate allocation failed"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn format_persistence_error(
    error: &OptimizerStateCodecError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        OptimizerStateCodecError::DescriptorAuthenticationFailed => {
            "complete optimizer-state descriptor authentication failed"
        }
        OptimizerStateCodecError::NeuronResetLedgerAuthenticationFailed => {
            "complete neuron-reset-generation ledger authentication failed"
        }
        OptimizerStateCodecError::InvalidDescriptor => {
            "optimizer-state descriptor must be exact canonical v1 JSON"
        }
        OptimizerStateCodecError::InvalidNeuronResetLedger => {
            "neuron-reset-generation ledger must be exact canonical v1 JSON"
        }
        OptimizerStateCodecError::InvalidResetEvent => {
            "saved reset event must be exact canonical v1 JSON"
        }
        OptimizerStateCodecError::ResetEventAuthenticationFailed => {
            "complete saved reset event authentication failed"
        }
        OptimizerStateCodecError::PayloadExtentOutOfBounds => {
            "optimizer-state whole-byte payload is empty or exceeds its bounded adapter"
        }
        OptimizerStateCodecError::NeuronResetLedgerResourceBound => {
            "neuron-reset-generation ledger exceeds its configuration-derived byte bound"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}
