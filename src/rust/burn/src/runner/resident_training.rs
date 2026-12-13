//! Public and resident runner graph entry points share the existing one-use reverse/update owner.

use kamerton_contracts::v1::TensorShape;

use super::{BurnTrainingError, BurnTrainingState, BurnTrainingStepCandidate};
use crate::engine::{
    BurnGraphForwardError, BurnGraphForwardResult, BurnGraphTarget, BurnResidentLoss,
    backward_resident_deferred, forward,
};

/// One nonadopted resident step whose scalar loss remains on device until cyclic FINISH.
pub(crate) type BurnDeferredTrainingStepCandidate = BurnTrainingStepCandidate<BurnResidentLoss>;

impl BurnTrainingState {
    /// Executes complete graph forward against the current parameter generation.
    ///
    /// # Errors
    ///
    /// Returns rust_burn's existing typed forward refusal without changing optimizer state.
    pub fn forward(
        &mut self,
        input_shape: &TensorShape,
        input_values: &[f32],
        batch_identity: &str,
    ) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
        forward(&mut self.engine, input_shape, input_values, batch_identity)
    }

    pub(crate) fn forward_resident(
        &mut self,
        input_shape: &TensorShape,
        input_values: &[f32],
        batch_identity: &str,
    ) -> Result<crate::engine::BurnResidentForwardResult, BurnGraphForwardError> {
        crate::engine::forward_resident(&mut self.engine, input_shape, input_values, batch_identity)
    }

    /// Retains actual forward stores for the existing explicit read-only diagnostics boundary.
    ///
    /// # Errors
    /// Returns the existing forward refusal; ordinary and resident train never select this path.
    pub fn forward_with_diagnostic_retention(
        &mut self,
        input_shape: &TensorShape,
        input_values: &[f32],
        batch_identity: &str,
    ) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
        crate::engine::forward_with_diagnostic_retention(
            &mut self.engine,
            input_shape,
            input_values,
            batch_identity,
        )
    }

    pub(crate) fn prepare_resident_training_step(
        &mut self,
        forward_result: &crate::engine::BurnResidentForwardResult,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
        freeze: &crate::optimizer::OptimizerFreezeSelection,
    ) -> Result<BurnTrainingStepCandidate, BurnTrainingError> {
        self.prepare_training_step_selected(forward_result, target, batch_identity, Some(freeze))
    }

    pub(crate) fn prepare_resident_training_step_deferred(
        &mut self,
        forward_result: &crate::engine::BurnResidentForwardResult,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
        freeze: &crate::optimizer::OptimizerFreezeSelection,
    ) -> Result<BurnDeferredTrainingStepCandidate, BurnTrainingError> {
        freeze.require_model(self.configuration.model_configuration())?;
        let source_parameter_generation_id = self.engine.parameter_generation_id().clone();
        let resident =
            backward_resident_deferred(&mut self.engine, forward_result, target, batch_identity)?;
        let prepared = self.prepare_step_pair(
            resident.gradients(),
            || resident.matmul_failure_detail(),
            Some(freeze),
        )?;
        self.build_candidate(
            source_parameter_generation_id,
            prepared,
            resident.into_loss(),
        )
    }

    pub(crate) fn adopt_deferred_training_step(
        &mut self,
        deferred: BurnDeferredTrainingStepCandidate,
    ) -> Result<BurnResidentLoss, BurnTrainingError> {
        self.adopt_candidate(deferred)
    }
}
