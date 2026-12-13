//! Runner wiring for one whole optimizer-owned resident step candidate.

use kamerton_configuration::OptimizerConfiguration;

use super::{CubeClOptimizerState, collect_buffers, collect_entries};
use crate::backend_adapter::CubeClResidentOptimizerPort;
use crate::engine::{
    CubeClGradientRegistry, CubeClParameterGenerationId, CubeClParameterRegistry,
    InitializedCubeClEngine,
};
use crate::optimizer::resident_step::{ResidentStepInputs, execute_step};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};

/// One complete private resident parameter-and-optimizer-state result.
pub struct CubeClOptimizerStepCandidate {
    parameter_registry: CubeClParameterRegistry,
    optimizer_state: CubeClOptimizerState,
}

impl CubeClOptimizerStepCandidate {
    /// Returns the fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &CubeClParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the complete fresh optimizer state bound to those parameters.
    #[must_use]
    pub const fn optimizer_state(&self) -> &CubeClOptimizerState {
        &self.optimizer_state
    }

    /// Transfers both mutually bound candidate owners without copying resident storage.
    #[must_use]
    pub fn into_parts(self) -> (CubeClParameterRegistry, CubeClOptimizerState) {
        (self.parameter_registry, self.optimizer_state)
    }
}

/// Builds one complete resident AdamW parameter-and-state candidate without mutating its sources.
///
/// Parameter, gradient, state, freeze, and generation authority are authenticated before device
/// work. All writes target fresh private allocations. The implementation advances dense cohort
/// products and the root update receipt exactly once, keeps wholly frozen q8 blocks byte-identical,
/// and computes hybrid updates from decoded old moments before canonical re-encoding. Only device
/// status words cross the host boundary; parameter/moment payloads remain resident.
///
/// The next freshness generation is the caller's phase authority, never recomputed from the new
/// parameter bytes: it must differ from the source generation, and it binds both the candidate
/// registry and the candidate state. The content fingerprint is explicitly deferred until an
/// external dump recomputes it from the actual parameter bytes. An
/// all-frozen step therefore keeps every parameter bit while still advancing the generation.
///
/// # Errors
///
/// Returns the first typed authority, inventory, numeric, extent, allocation, launch, status, or
/// final-generation refusal without exposing a partial candidate or changing either source owner.
pub fn apply_step(
    engine: &InitializedCubeClEngine,
    optimizer_configuration: &OptimizerConfiguration,
    (gradients, optimizer_state): (&CubeClGradientRegistry<impl Sized>, &CubeClOptimizerState),
    freeze_selection: &OptimizerFreezeSelection,
    next_generation: &CubeClParameterGenerationId,
) -> Result<CubeClOptimizerStepCandidate, OptimizerStepError> {
    let parameters = collect_buffers(
        engine
            .parameter_registry()
            .entries()
            .iter()
            .map(|entry| entry.tensor()),
    )?;
    let gradient_buffers = collect_buffers(gradients.entries().iter().map(|entry| entry.tensor()))?;
    let port = CubeClResidentOptimizerPort::new(engine);
    let candidate = execute_step(
        &port,
        ResidentStepInputs {
            model: &engine.model_configuration(),
            optimizer: optimizer_configuration,
            parameters: engine.parameter_registry(),
            gradients,
            state: optimizer_state,
            parameter_buffers: &parameters,
            gradient_buffers: &gradient_buffers,
            freeze: freeze_selection,
            next_generation: next_generation.as_str(),
        },
    )?;
    // Only runner wiring creates the engine registry from optimizer-selected complete buffers.
    // The content fingerprint remains deferred, exactly as for the original resident step.
    let entries = collect_entries(candidate.parameters)?;
    let parameter_registry =
        CubeClParameterRegistry::from_resident(entries, next_generation.clone(), None);
    Ok(CubeClOptimizerStepCandidate {
        parameter_registry,
        optimizer_state: candidate.state,
    })
}
