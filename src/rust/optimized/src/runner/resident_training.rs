//! Resident ordered native training through the same one-step owners, with no state artifact loop.

use super::composition_error::CompositionError;
use crate::engine::{BackwardResult, Engine, PreparedTrainingInput, Target};
use kamerton_configuration::InitializationRecord;
use kamerton_host_optimizer::{OptimizerFreezeSelection, OptimizerStateAndLedger};

impl Engine {
    /// Composes one borrowed-input graph candidate with the existing optimizer-owned step.
    ///
    /// # Errors
    /// Every failure preserves incoming parameter and optimizer owners before paired adoption.
    pub fn train_step_borrowed(
        &mut self,
        current: &mut OptimizerStateAndLedger,
        input: &PreparedTrainingInput,
        batch_identity: &str,
        target: Target<'_>,
        freeze: &OptimizerFreezeSelection,
        initialization: &InitializationRecord,
    ) -> Result<BackwardResult, CompositionError> {
        let backward = self.prepare_borrowed_training_step(input, batch_identity, target)?;
        self.apply_optimizer(current, backward.gradients(), freeze, initialization)?;
        Ok(backward)
    }
}
