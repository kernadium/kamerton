//! Typed refusals for one complete resident rust_burn optimizer reset candidate.

use core::fmt;

use kamerton_contracts::v1::{NeuronResetGenerationLedgerError, OptimizerResetRepresentationError};

use super::{OptimizerParameterSourceError, OptimizerStateError, OptimizerStepError};

/// A material provider could not produce one complete authenticated response.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerResetMaterialProviderError {
    /// Material could not be produced for a non-numeric reason.
    Refused,
    /// The provider detected a produced NaN or infinity.
    NonFiniteValue,
}

impl fmt::Display for OptimizerResetMaterialProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Refused => "reset material provider refused",
            Self::NonFiniteValue => "reset material provider produced a nonfinite value",
        })
    }
}

impl std::error::Error for OptimizerResetMaterialProviderError {}

/// One refusal returned before a complete reset candidate can be published.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OptimizerResetError {
    /// One external identity or frozen decision binding is invalid.
    InvalidAuthority(&'static str),
    /// The current parameter inventory or generation could not authenticate.
    ParameterState(OptimizerStateError),
    /// The current neuron reset ledger could not authenticate.
    Continuity(NeuronResetGenerationLedgerError),
    /// The current state or a resident transition violated its closed domain.
    Transition(OptimizerStepError),
    /// The selection is empty, unordered, duplicated, or outside GRAPH-001.
    InvalidSelection,
    /// A selected coordinate reached the complete PRNG-001 generation ceiling.
    GenerationExhausted,
    /// The external material provider refused the complete request.
    MaterialProvider(OptimizerResetMaterialProviderError),
    /// Provider material disagrees with its request, shape, digest, or numeric domain.
    InvalidMaterial(&'static str),
    /// A completed reset did not produce one new parameter generation.
    ParameterGenerationUnchanged,
    /// A checked extent cannot be represented by this target.
    ExtentUnrepresentable,
    /// Complete private candidate metadata could not be reserved.
    AllocationFailed,
}

impl From<OptimizerParameterSourceError> for OptimizerResetError {
    fn from(value: OptimizerParameterSourceError) -> Self {
        Self::ParameterState(value.into())
    }
}

impl From<OptimizerResetRepresentationError> for OptimizerResetError {
    fn from(value: OptimizerResetRepresentationError) -> Self {
        Self::from(kamerton_host_optimizer::reset::ResetFailureKind::from(
            value,
        ))
    }
}

kamerton_host_optimizer::impl_resident_reset_error_traits!(
    OptimizerResetError,
    OptimizerStateError,
    NeuronResetGenerationLedgerError,
    OptimizerStepError,
    OptimizerResetMaterialProviderError
);

kamerton_host_optimizer::impl_reset_failure_conversion!(
    OptimizerResetError,
    nonfinite => Self::Transition(OptimizerStepError::NonFiniteStepValue)
);
