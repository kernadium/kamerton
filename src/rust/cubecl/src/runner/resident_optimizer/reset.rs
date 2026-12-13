//! Runner wiring of complete optimizer-owned reset state, raw parameters and publication.
use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};

use super::reset_fingerprint::authenticate_candidate;
use super::{CubeClOptimizerState, collect_buffers, collect_entries};
use crate::backend_adapter::CubeClResidentOptimizerPort;
use crate::engine::{
    CubeClParameterGenerationId, CubeClParameterRegistry, InitializedCubeClEngine,
};
use crate::optimizer::resident_reset::{ResidentResetInputs, execute_reset};
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, OptimizerResetError, OptimizerResetMaterialProvider,
    OptimizerResetPublication, OptimizerResetRequest,
};

/// One complete private resident parameter, optimizer-state, and publication candidate.
pub struct CubeClOptimizerResetCandidate {
    parameter_registry: CubeClParameterRegistry,
    optimizer_state: CubeClOptimizerState,
    publication: OptimizerResetPublication,
}

impl CubeClOptimizerResetCandidate {
    /// Returns the fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &CubeClParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the fresh optimizer state bound to those parameters.
    #[must_use]
    pub const fn optimizer_state(&self) -> &CubeClOptimizerState {
        &self.optimizer_state
    }

    /// Returns the advanced ledger and event candidate.
    #[must_use]
    pub const fn publication(&self) -> &OptimizerResetPublication {
        &self.publication
    }

    /// Transfers the three mutually authenticated candidate owners for runner-level adoption.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        CubeClParameterRegistry,
        CubeClOptimizerState,
        OptimizerResetPublication,
    ) {
        (
            self.parameter_registry,
            self.optimizer_state,
            self.publication,
        )
    }
}

/// Builds one complete resident reset candidate without mutating or adopting either source owner.
///
/// The optimizer authenticates the admitted configuration, parameter generation, state layout,
/// canonical continuity ledger, explicit sorted coordinates, provider echo, reset-slice metadata,
/// payload digests, and finite binary32 values before any runtime allocation. Device work targets
/// fresh parameter and state buffers, resets only the three selected projection slices, re-encodes
/// each intersecting q8 block once, preserves the root update receipt, and reads back the complete
/// final parameters only to authenticate their required generation identity. The runner remains
/// the sole owner of later live-engine adoption and artifact publication.
///
/// # Errors
///
/// Returns the first typed authority, selection, continuity, material, resident-transition,
/// numeric, generation, or allocation refusal without exposing a partial candidate.
pub fn reset_state<Provider>(
    engine: &InitializedCubeClEngine,
    configuration: &AdmittedConfiguration,
    (current_state, current_ledger): (&CubeClOptimizerState, &OptimizerNeuronResetGenerationLedger),
    request: OptimizerResetRequest<'_>,
    material_provider: &Provider,
    next_generation: &CubeClParameterGenerationId,
) -> Result<CubeClOptimizerResetCandidate, OptimizerResetError>
where
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    if engine.model_configuration() != *configuration.model_configuration() {
        return Err(OptimizerResetError::InvalidAuthority("configuration"));
    }
    let parameters = collect_buffers(
        engine
            .parameter_registry()
            .entries()
            .iter()
            .map(|entry| entry.tensor()),
    )?;
    let port = CubeClResidentOptimizerPort::new(engine);
    let candidate = execute_reset(
        &port,
        ResidentResetInputs {
            configuration,
            parameters: engine.parameter_registry(),
            parameter_buffers: &parameters,
            state: current_state,
            ledger: current_ledger,
            request,
            provider: material_provider,
            next_generation: next_generation.as_str(),
        },
    )?;
    let entries = collect_entries(candidate.parameters)?;
    let fingerprint = authenticate_candidate(
        &port,
        &ParameterShapePlan::new(configuration.model_configuration()),
        &entries,
    )?;
    let parameter_registry =
        CubeClParameterRegistry::from_resident(entries, next_generation.clone(), Some(fingerprint));
    Ok(CubeClOptimizerResetCandidate {
        parameter_registry,
        optimizer_state: candidate.state,
        publication: candidate.publication,
    })
}
