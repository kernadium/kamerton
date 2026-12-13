//! Typed refusals for authenticated optimizer-state loading.

use core::fmt;

use kamerton_configuration::ConfigurationError;
use kamerton_host_optimizer::resident::ResidentLayoutError;
use kamerton_tensorpack::TensorPackError;

use super::{OptimizerStateAllocationError, OptimizerStateError};

/// One refusal before a complete resident optimizer-state candidate is returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerStateLoadError {
    /// The live parameter source or configuration-owned plan was refused.
    State(OptimizerStateError),
    /// The exact descriptor extent is outside its closed resource boundary.
    DescriptorExtentOutOfBounds,
    /// The external descriptor identity is not lowercase SHA-256.
    InvalidDescriptorSha256,
    /// The descriptor bytes do not match their declared extent.
    DescriptorByteCountMismatch {
        /// Externally declared byte count.
        declared: u64,
        /// Observed complete byte count.
        actual: u64,
    },
    /// The descriptor bytes do not match their external digest.
    DescriptorAuthenticationFailed,
    /// The authenticated descriptor does not satisfy its closed canonical grammar.
    InvalidDescriptor,
    /// A valid persisted projection differs from the independently derived target in this field.
    CompatibilityMismatch(&'static str),
    /// The admitted configuration does not contain optimizer values.
    MissingOptimizerConfiguration,
    /// The descriptor names a different optimizer-state variant.
    OptimizerVariantMismatch,
    /// The descriptor names a different live parameter generation.
    ParameterGenerationMismatch,
    /// One contained member does not match its descriptor-owned extent.
    MemberByteCountMismatch {
        /// Stable member role.
        role: &'static str,
        /// Descriptor-owned byte count.
        declared: u64,
        /// Observed complete byte count.
        actual: u64,
    },
    /// The neuron reset ledger exceeds its configuration-derived resource boundary.
    LedgerExtentOutOfBounds,
    /// The neuron reset ledger does not match its descriptor-owned digest.
    LedgerAuthenticationFailed,
    /// The authenticated ledger does not satisfy its closed canonical grammar.
    InvalidLedger,
    /// The state member extent differs from the exact configuration-derived TensorPack extent.
    StateExtentMismatch {
        /// Exact configuration-derived byte count.
        expected: u64,
        /// Descriptor-owned and observed byte count.
        actual: u64,
    },
    /// The shared TensorPack reader refused the complete state member.
    TensorPack(TensorPackError),
    /// Record name, order, shape, dtype, or count differs from the required state inventory.
    StateInventoryMismatch,
    /// One persisted binary32 state value is nonfinite.
    NonFiniteStateValue,
    /// One finite persisted state value violates its closed domain or canonical representation.
    InvalidStateValue,
    /// A checked host count or byte extent overflowed.
    ResourceBudgetOverflow,
    /// Private candidate metadata could not be reserved.
    AllocationFailed,
    /// The consumer-owned device allocation port refused the private candidate.
    Allocation(OptimizerStateAllocationError),
}

impl From<OptimizerStateError> for OptimizerStateLoadError {
    fn from(value: OptimizerStateError) -> Self {
        Self::State(value)
    }
}

impl From<ResidentLayoutError> for OptimizerStateLoadError {
    fn from(value: ResidentLayoutError) -> Self {
        Self::State(value.into())
    }
}

impl From<ConfigurationError> for OptimizerStateLoadError {
    fn from(value: ConfigurationError) -> Self {
        Self::State(OptimizerStateError::from(value))
    }
}

impl From<TensorPackError> for OptimizerStateLoadError {
    fn from(value: TensorPackError) -> Self {
        Self::TensorPack(value)
    }
}

impl From<OptimizerStateAllocationError> for OptimizerStateLoadError {
    fn from(value: OptimizerStateAllocationError) -> Self {
        Self::Allocation(value)
    }
}

impl fmt::Display for OptimizerStateLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => write!(formatter, "optimizer state authority refused: {error}"),
            Self::DescriptorByteCountMismatch { declared, actual } => write!(
                formatter,
                "optimizer-state descriptor declares {declared} bytes but contains {actual}"
            ),
            Self::MemberByteCountMismatch {
                role,
                declared,
                actual,
            } => write!(
                formatter,
                "optimizer-state {role} declares {declared} bytes but contains {actual}"
            ),
            Self::StateExtentMismatch { expected, actual } => write!(
                formatter,
                "optimizer-state TensorPack requires {expected} bytes but contains {actual}"
            ),
            Self::TensorPack(error) => {
                write!(formatter, "optimizer-state TensorPack refused: {error}")
            }
            Self::Allocation(error) => write!(formatter, "optimizer-state upload refused: {error}"),
            Self::DescriptorExtentOutOfBounds
            | Self::InvalidDescriptorSha256
            | Self::DescriptorAuthenticationFailed
            | Self::InvalidDescriptor
            | Self::MissingOptimizerConfiguration
            | Self::OptimizerVariantMismatch
            | Self::ParameterGenerationMismatch
            | Self::LedgerExtentOutOfBounds
            | Self::LedgerAuthenticationFailed
            | Self::InvalidLedger
            | Self::StateInventoryMismatch
            | Self::NonFiniteStateValue
            | Self::InvalidStateValue
            | Self::ResourceBudgetOverflow
            | Self::AllocationFailed => formatter.write_str(simple_message(self)),
            Self::CompatibilityMismatch(field) => {
                write!(
                    formatter,
                    "optimizer-state compatibility differs at {field}"
                )
            }
        }
    }
}

fn simple_message(error: &OptimizerStateLoadError) -> &'static str {
    descriptor_message(error)
        .or_else(|| authority_message(error))
        .or_else(|| payload_message(error))
        .unwrap_or("optimizer-state load refused")
}

const fn descriptor_message(error: &OptimizerStateLoadError) -> Option<&'static str> {
    match error {
        OptimizerStateLoadError::DescriptorExtentOutOfBounds => {
            Some("optimizer-state descriptor extent is out of bounds")
        }
        OptimizerStateLoadError::InvalidDescriptorSha256 => {
            Some("optimizer-state descriptor SHA-256 identity is not canonical")
        }
        OptimizerStateLoadError::DescriptorAuthenticationFailed => {
            Some("optimizer-state descriptor authentication failed")
        }
        OptimizerStateLoadError::InvalidDescriptor => {
            Some("optimizer-state descriptor is not canonical")
        }
        _ => None,
    }
}

const fn authority_message(error: &OptimizerStateLoadError) -> Option<&'static str> {
    match error {
        OptimizerStateLoadError::MissingOptimizerConfiguration => {
            Some("optimizer-state load requires a training configuration")
        }
        OptimizerStateLoadError::OptimizerVariantMismatch => {
            Some("optimizer-state variant does not match")
        }
        OptimizerStateLoadError::ParameterGenerationMismatch => {
            Some("optimizer-state parameter generation does not match")
        }
        _ => None,
    }
}

const fn payload_message(error: &OptimizerStateLoadError) -> Option<&'static str> {
    match error {
        OptimizerStateLoadError::LedgerExtentOutOfBounds => {
            Some("optimizer-state ledger extent is out of bounds")
        }
        OptimizerStateLoadError::LedgerAuthenticationFailed => {
            Some("optimizer-state ledger authentication failed")
        }
        OptimizerStateLoadError::InvalidLedger => Some("optimizer-state ledger is not canonical"),
        OptimizerStateLoadError::StateInventoryMismatch => {
            Some("optimizer-state TensorPack inventory does not match")
        }
        OptimizerStateLoadError::NonFiniteStateValue => {
            Some("optimizer-state value must be finite")
        }
        OptimizerStateLoadError::InvalidStateValue => {
            Some("optimizer-state value is outside its closed domain")
        }
        OptimizerStateLoadError::ResourceBudgetOverflow => {
            Some("optimizer-state resource arithmetic overflowed")
        }
        OptimizerStateLoadError::AllocationFailed => {
            Some("optimizer-state candidate metadata allocation failed")
        }
        _ => None,
    }
}

impl std::error::Error for OptimizerStateLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::TensorPack(error) => Some(error),
            Self::Allocation(error) => Some(error),
            _ => None,
        }
    }
}
