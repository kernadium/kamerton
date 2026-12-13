//! Exit classes for optimizer update and reset refusals (OPT-STATE-001 `transaction_and_refusal`).
//!
//! A valid persisted state whose identity or generation disagrees with the request, and an
//! incompatible or unrecognized update, are usage (exit 2); malformed or unauthentic persisted
//! state is exit 4; a nonfinite value is exit 3; everything else after admission is exit 1.

use crate::CubeClTrainingAdoptionError;
use crate::optimizer::{
    OptimizerResetError, OptimizerStateDumpError, OptimizerStateLoadError, OptimizerStepError,
};

use super::operation_failure::{OperationFailure, OperationFailureClass};

pub(super) fn load(error: OptimizerStateLoadError) -> OperationFailure {
    use OptimizerStateLoadError as Load;
    let class = if matches!(
        error,
        Load::CompatibilityMismatch(_)
            | Load::OptimizerVariantMismatch
            | Load::ParameterGenerationMismatch
            | Load::MissingOptimizerConfiguration
            | Load::State(_)
    ) {
        OperationFailureClass::Usage
    } else if matches!(error, Load::NonFiniteStateValue) {
        OperationFailureClass::NonFinite
    } else if matches!(
        error,
        Load::ResourceBudgetOverflow | Load::AllocationFailed | Load::Allocation(_)
    ) {
        OperationFailureClass::Failed
    } else {
        OperationFailureClass::Io
    };
    OperationFailure::classified(class, error)
}

pub(super) fn step(error: OptimizerStepError) -> OperationFailure {
    use OptimizerStepError as Step;
    let class = if matches!(
        error,
        Step::CompatibilityMismatch(_)
            | Step::ParameterGenerationMismatch
            | Step::InventoryMismatch
            | Step::InvalidFreezeSelection
            | Step::Configuration(_)
    ) {
        OperationFailureClass::Usage
    } else if matches!(error, Step::NonFinite(_)) {
        OperationFailureClass::NonFinite
    } else {
        OperationFailureClass::Failed
    };
    OperationFailure::classified(class, error)
}

pub(super) fn adoption(error: CubeClTrainingAdoptionError) -> OperationFailure {
    match error {
        CubeClTrainingAdoptionError::OptimizerStep(error) => step(error),
        CubeClTrainingAdoptionError::Continuity(error) => load(error),
        CubeClTrainingAdoptionError::OptimizerReset(error) => reset(error),
        CubeClTrainingAdoptionError::StaleCandidate => OperationFailure::failed(error),
        mismatch => OperationFailure::usage(mismatch),
    }
}

/// An unordered, out-of-range or exhausted selection is usage (exit 2); a refused transition is
/// classified as a step; everything else in a reset is exit 1.
fn reset(error: OptimizerResetError) -> OperationFailure {
    match error {
        OptimizerResetError::InvalidSelection | OptimizerResetError::GenerationExhausted => {
            OperationFailure::usage(error)
        }
        OptimizerResetError::Transition(error) => step(error),
        other => OperationFailure::failed(other),
    }
}

pub(super) fn dump(error: OptimizerStateDumpError) -> OperationFailure {
    OperationFailure::failed(error)
}
