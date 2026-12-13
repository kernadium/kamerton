//! Immutable values for one generation-bound optimizer apply transaction.

use super::{
    OptimizerFreezeSelection, OptimizerGradientSource, OptimizerParameterSource, OptimizerState,
};

/// One immutable generation-bound optimizer apply request.
pub struct OptimizerStepRequest<'input> {
    pub(super) parameter_source: &'input dyn OptimizerParameterSource,
    pub(super) gradient_source: &'input dyn OptimizerGradientSource,
    pub(super) optimizer_state: &'input OptimizerState,
    pub(super) freeze_selection: &'input OptimizerFreezeSelection,
}

impl<'input> OptimizerStepRequest<'input> {
    /// Binds complete immutable parameter, gradient, state, and freeze inputs.
    #[must_use]
    pub const fn new(
        parameter_source: &'input dyn OptimizerParameterSource,
        gradient_source: &'input dyn OptimizerGradientSource,
        optimizer_state: &'input OptimizerState,
        freeze_selection: &'input OptimizerFreezeSelection,
    ) -> Self {
        Self {
            parameter_source,
            gradient_source,
            optimizer_state,
            freeze_selection,
        }
    }
}

/// One complete private parameter-and-state result ready for a single adoption.
pub struct OptimizerStepCandidate {
    pub(super) parameter_source: Box<dyn OptimizerParameterSource>,
    pub(super) optimizer_state: OptimizerState,
}

impl OptimizerStepCandidate {
    /// Returns the privately staged next parameter generation.
    #[must_use]
    pub fn parameter_source(&self) -> &dyn OptimizerParameterSource {
        self.parameter_source.as_ref()
    }

    /// Returns the complete next optimizer state bound to those parameters.
    #[must_use]
    pub const fn optimizer_state(&self) -> &OptimizerState {
        &self.optimizer_state
    }

    /// Transfers the complete candidate to its native owner without dropping source provenance.
    #[must_use]
    pub fn into_parts(self) -> (Box<dyn OptimizerParameterSource>, OptimizerState) {
        (self.parameter_source, self.optimizer_state)
    }
}
