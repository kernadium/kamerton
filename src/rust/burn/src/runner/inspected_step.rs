//! Ordinary publication boundary over the same reverse and resident optimizer mechanism.

use super::{
    BurnTrainingError, BurnTrainingState, BurnTrainingStepCandidate, copy_text, require_candidate,
};
use crate::backend_adapter::BurnOptimizerContext;
use crate::engine::{BurnGraphBackwardResult, BurnGraphForwardResult, BurnGraphTarget};
use crate::optimizer::OptimizerFreezeSelection;
use crate::runner::{apply_step_with_freeze, into_adoptable_step};
use std::rc::Rc;

impl BurnTrainingState {
    /// Captures the mandatory ordinary gradient artifact from the same reverse pass. The registry
    /// still owns its resident tensors; the optimizer does not upload the exported host copy.
    pub(crate) fn prepare_inspected_training_step(
        &mut self,
        prediction: &BurnGraphForwardResult,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
        freeze: &OptimizerFreezeSelection,
    ) -> Result<(BurnGraphBackwardResult, BurnTrainingStepCandidate), BurnTrainingError> {
        freeze.require_model(self.configuration.model_configuration())?;
        let result = crate::engine::backward(&mut self.engine, prediction, target, batch_identity)?;
        let context = BurnOptimizerContext::with_program_cache(
            &self.engine,
            Rc::clone(&self.optimizer_program_cache),
        )?;
        let step = apply_step_with_freeze(
            &self.configuration,
            &context,
            result.gradient_registry(),
            &self.optimizer_state,
            freeze,
        )?;
        let (parameter_registry, optimizer_state, batch_identity) = into_adoptable_step(step)?;
        let candidate = BurnTrainingStepCandidate {
            source_parameter_generation_id: self.engine.parameter_generation_id().clone(),
            configuration_sha256: copy_text(self.configuration.configuration_sha256())?,
            batch_identity,
            loss: result.loss(),
            device: self.engine.device().clone(),
            source_optimizer_state: Rc::downgrade(&self.optimizer_state),
            parameter_registry,
            optimizer_state,
        };
        require_candidate(
            &self.configuration,
            &self.engine,
            &self.optimizer_state,
            &candidate,
        )?;
        Ok((result, candidate))
    }
}
