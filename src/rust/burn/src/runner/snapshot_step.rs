//! Loss-free ordinary snapshot update over the same native optimizer and live state owner.

use super::{
    BurnTrainingError, BurnTrainingState, copy_text, require_live_authority, require_parameter_plan,
};
use crate::backend_adapter::BurnOptimizerContext;
use crate::engine::BurnGradientRegistry;
use crate::optimizer::OptimizerFreezeSelection;
use crate::runner::{apply_step_with_freeze, into_adoptable_step};
use std::rc::Rc;

impl BurnTrainingState {
    // Preparation and adoption occur inside one exclusive owner borrow. No caller can replace
    // the live state between them; every fallible check precedes the final ownership moves.
    /// Applies an authenticated gradient snapshot under `freeze` and atomically adopts the result.
    ///
    /// # Errors
    ///
    /// Returns a typed authority, freeze, optimizer, or generation refusal without mutating state.
    pub fn apply_snapshot_gradients(
        &mut self,
        gradients: &BurnGradientRegistry,
        freeze: &OptimizerFreezeSelection,
    ) -> Result<(), BurnTrainingError> {
        require_live_authority(self)?;
        freeze.require_model(self.configuration.model_configuration())?;
        let context = BurnOptimizerContext::with_program_cache(
            &self.engine,
            Rc::clone(&self.optimizer_program_cache),
        )?;
        let candidate = apply_step_with_freeze(
            &self.configuration,
            &context,
            gradients,
            &self.optimizer_state,
            freeze,
        )?;
        if candidate.configuration_sha256() != self.configuration.configuration_sha256()
            || candidate.source_parameter_generation_id()
                != self.engine.parameter_generation_id().as_str()
            || candidate.batch_identity() != gradients.batch_identity()
        {
            return Err(BurnTrainingError::CandidateMismatch);
        }
        let (parameters, optimizer_state, _) = into_adoptable_step(candidate)?;
        require_parameter_plan(&self.configuration, &parameters)?;
        if parameters.generation_id().as_str() != optimizer_state.parameter_generation_id() {
            return Err(BurnTrainingError::CandidateGenerationMismatch);
        }
        let source_configuration = copy_text(self.configuration.configuration_sha256())?;
        self.optimizer_state = Rc::new(optimizer_state);
        self.optimizer_state_source_configuration_sha256 = source_configuration;
        self.engine.adopt_parameter_registry(parameters);
        Ok(())
    }
}
