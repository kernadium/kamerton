//! Explicit reset-neurons composition using the moved family reset/PRNG mechanism.

use super::composition_error::CompositionError;
use crate::engine::{Engine, Parameters};
use kamerton_configuration::{InitializationRecord, ParameterShapePlan};
use kamerton_host_optimizer as optimizer;
use kamerton_host_parameters::{EngineStateDump, ParameterGenerationId, ParameterRegistry};
use kamerton_host_runner::parameter_adapters::{
    NativeParameterTransaction, RegistryParameterSource, ResetMaterialProvider, completed_values,
};
use optimizer::{
    OptimizerResetCoordinate, OptimizerResetError, OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
};

/// One authenticated explicit reset action; no adaptive policy or gradient work is inferred.
pub struct ResetAction<'input> {
    /// Canonical numerically ordered complete reset coordinates.
    pub coordinates: &'input [OptimizerResetCoordinate],
    /// Exact authenticated current reset ledger bytes.
    pub ledger: &'input [u8],
    /// Exact authenticated reset request digest.
    pub request_sha256: &'input str,
}

/// Complete serialized outputs prepared before paired native adoption.
pub struct ResetResult {
    /// Complete next binary32 master parameters with their independent byte identity.
    pub parameters: EngineStateDump,
    /// Complete next optimizer descriptor, state, and lineage ledger.
    pub optimizer: OptimizerStateArtifactPayloads,
    /// Exact canonical authenticated neuron reset event.
    pub event: Vec<u8>,
}

impl Engine {
    /// Performs explicit reset with no batch, preserving both live owners on every refusal.
    ///
    /// # Errors
    /// Refuses request, coordinate, lineage, continuation, PRNG, staging, or serialization failure.
    pub fn reset_neurons(
        &mut self,
        current: &mut OptimizerStateAndLedger,
        initialization: &InitializationRecord,
        action: ResetAction<'_>,
    ) -> Result<ResetResult, CompositionError> {
        require_reset_authority(self, current, initialization)?;
        let plan = ParameterShapePlan::new(&self.model());
        let policy = self
            .configuration
            .optimizer_configuration()
            .ok_or(CompositionError::Authority)?;
        let source = RegistryParameterSource::new(&self.parameters.registry);
        let ledger_sha256 = kamerton_cryptography::sha256_hex(action.ledger);
        let request = optimizer::OptimizerResetRequest::new(
            &source,
            current,
            action.coordinates,
            action.ledger,
            optimizer::OptimizerResetAuthorityValues {
                engine_id: "rust_optimized",
                configuration_identity: optimizer::RESET_CONFIGURATION_IDENTITY,
                configuration_sha256: self.configuration.configuration_sha256(),
                current_parameter_generation_id: self.parameters.registry.generation_id(),
                initialization_record: initialization,
                generation_ledger_sha256: &ledger_sha256,
                action_identity_sha256: action.request_sha256,
                policy_identity_sha256: None,
                neuron_reset_prng_id: optimizer::neuron_reset_prng_identity()
                    .map_err(OptimizerResetError::InvalidAuthority)?,
            },
        );
        let provider = ResetMaterialProvider {
            configuration: &self.configuration,
            initialization,
            generation: self.parameters.registry.generation_id(),
        };
        let candidate = optimizer::reset_state(
            &plan,
            policy,
            self.configuration.configuration_sha256(),
            request,
            &provider,
            |generation| parameter_transaction(plan, &self.parameters.registry, generation),
        )?;
        let (source, next, event) = candidate.into_parts();
        let generation = ParameterGenerationId::parse(
            source
                .parameter_generation_id()
                .map_err(|_| CompositionError::Authority)?,
        )
        .map_err(|_| CompositionError::Authority)?;
        let parameters = self
            .parameters
            .next(generation, completed_values(&plan, source.as_ref())?)?;
        super::optimizer_adoption::require_optimizer(
            &parameters,
            &next,
            &self.configuration,
            initialization,
        )?;
        let result = prepare_result(
            &parameters,
            &next,
            &self.configuration,
            initialization,
            event,
        )?;
        let prepared =
            crate::engine::PreparedCompute::new(&parameters, self.profile, &self.execution)?;
        self.adopt_prepared(parameters, prepared);
        *current = next;
        Ok(result)
    }
}

fn require_reset_authority(
    engine: &Engine,
    current: &OptimizerStateAndLedger,
    initialization: &InitializationRecord,
) -> Result<(), CompositionError> {
    if engine.configuration.workload_configuration().is_some() {
        return Err(CompositionError::Authority);
    }
    super::optimizer_adoption::require_optimizer(
        &engine.parameters,
        current,
        &engine.configuration,
        initialization,
    )
}

fn parameter_transaction(
    plan: ParameterShapePlan,
    parameters: &ParameterRegistry,
    generation: &str,
) -> Result<Box<dyn optimizer::OptimizerParameterUpdateTransaction>, OptimizerResetError> {
    NativeParameterTransaction::new(plan, parameters, generation.to_owned())
        .map(
            |transaction| -> Box<dyn optimizer::OptimizerParameterUpdateTransaction> {
                Box::new(transaction)
            },
        )
        .map_err(|_| OptimizerResetError::ParameterTransaction)
}

fn prepare_result(
    parameters: &Parameters,
    next: &OptimizerStateAndLedger,
    configuration: &kamerton_configuration::AdmittedConfiguration,
    initialization: &InitializationRecord,
    event: Vec<u8>,
) -> Result<ResetResult, CompositionError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(&parameters.registry);
    let bindings = optimizer::OptimizerStateBindings::new(&plan, configuration, &source)?;
    Ok(ResetResult {
        parameters: parameters.dump()?,
        optimizer: optimizer::dump_state(&bindings, next, initialization)?,
        event,
    })
}
