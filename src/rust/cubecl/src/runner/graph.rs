//! Public materialized and private resident graph evaluation over the current training owner.
use super::CubeClTrainingState;
use crate::{
    CubeClGraphBackwardError, CubeClGraphBackwardResult, CubeClGraphForwardError,
    CubeClGraphForwardResult, CubeClGraphTarget,
};
use kamerton_contracts::v1::TensorShape;

impl CubeClTrainingState {
    /// Executes graph forward against the runner's current parameter owner.
    ///
    /// # Errors
    /// Returns the engine's typed forward refusal without changing optimizer or continuity state.
    pub fn forward(
        &mut self,
        input_shape: &TensorShape,
        input_values: &[f32],
        batch_identity: &str,
    ) -> Result<CubeClGraphForwardResult, CubeClGraphForwardError> {
        let workload = self
            .configuration
            .workload_configuration()
            .copied()
            .ok_or(CubeClGraphForwardError::MissingWorkload)?;
        crate::engine::forward(
            &mut self.engine,
            workload,
            input_shape,
            input_values,
            batch_identity,
        )
    }

    /// Consumes the exact matching forward authority and returns complete graph gradients.
    ///
    /// # Errors
    /// Returns the engine's typed backward refusal without changing optimizer or continuity state.
    pub fn backward(
        &mut self,
        forward_result: &CubeClGraphForwardResult,
        target: &CubeClGraphTarget<'_>,
        batch_identity: &str,
    ) -> Result<CubeClGraphBackwardResult, CubeClGraphBackwardError> {
        crate::engine::backward(&mut self.engine, forward_result, target, batch_identity)
    }

    /// Executes the same one-use backward, retaining actual device buffers for explicit diagnostics.
    ///
    /// # Errors
    ///
    /// Returns the same target, authority, and numerical failures as [`Self::backward`].
    pub fn backward_with_diagnostics(
        &mut self,
        forward: &CubeClGraphForwardResult,
        target: &CubeClGraphTarget<'_>,
        batch_identity: &str,
    ) -> Result<CubeClGraphBackwardResult, CubeClGraphBackwardError> {
        crate::engine::backward_with_diagnostics(&mut self.engine, forward, target, batch_identity)
    }

    /// Private training forward preserves every graph store but publishes no prediction payload.
    pub(crate) fn forward_resident(
        &mut self,
        input_shape: &TensorShape,
        input_values: &[f32],
        batch_identity: &str,
    ) -> Result<CubeClGraphForwardResult<()>, CubeClGraphForwardError> {
        let workload = self
            .configuration
            .workload_configuration()
            .copied()
            .ok_or(CubeClGraphForwardError::MissingWorkload)?;
        crate::engine::forward_resident(
            &mut self.engine,
            workload,
            input_shape,
            input_values,
            batch_identity,
        )
    }

    /// Private training backward validates device gradients without materializing their payloads.
    pub(crate) fn backward_resident(
        &mut self,
        forward_result: &CubeClGraphForwardResult<()>,
        target: &CubeClGraphTarget<'_>,
        batch_identity: &str,
    ) -> Result<CubeClGraphBackwardResult<()>, CubeClGraphBackwardError> {
        crate::engine::backward_resident(&mut self.engine, forward_result, target, batch_identity)
    }

    /// Cyclic session backward keeps both gradients and scalar loss resident on device.
    pub(crate) fn backward_resident_deferred(
        &mut self,
        forward_result: &CubeClGraphForwardResult<()>,
        target: &CubeClGraphTarget<'_>,
        batch_identity: &str,
    ) -> Result<crate::engine::CubeClDeferredBackward, CubeClGraphBackwardError> {
        crate::engine::backward_resident_deferred(
            &mut self.engine,
            forward_result,
            target,
            batch_identity,
        )
    }
}
