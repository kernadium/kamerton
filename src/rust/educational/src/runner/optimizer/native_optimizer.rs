//! Complete native engine/optimizer candidate preparation followed by one paired adoption.

use crate::configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};
use crate::engine::{InitializedEngine, ParameterUpdate};
use crate::optimizer::{
    self, OptimizerFreezeSelection, OptimizerStateAndLedger, OptimizerStateArtifactPayloads,
    OptimizerStateBindings, OptimizerStepError, OptimizerStepRequest,
};

use super::super::{NativeOptimizerError, NativeOptimizerGradients};
use super::native_optimizer_transaction::{NativeParameterTransaction, completed_values};
use super::optimizer_parameter_source::RegistryParameterSource;

/// Applies one authenticated native optimizer transaction and adopts both complete owners.
///
/// Original source provenance comes from
/// [`super::native_optimizer_gradients::evaluate_optimizer_gradients`]. This native composition
/// does not enable process snapshot roles or alter the consumer-owned optimizer core.
///
/// # Errors
///
/// Every configuration, stale-gradient, state, numeric, staging, and adoption refusal leaves both
/// live owners and the engine's existing activation authority unchanged.
pub fn apply_native_optimizer(
    engine: &mut InitializedEngine,
    current: &mut OptimizerStateAndLedger,
    configuration: &AdmittedConfiguration,
    gradients: &NativeOptimizerGradients,
    freeze: &OptimizerFreezeSelection,
    initialization: &InitializationRecord,
) -> Result<(), NativeOptimizerError> {
    PreparedOptimizerStep::prepare(
        engine,
        current,
        configuration,
        gradients,
        freeze,
        initialization,
    )?
    .adopt(engine, current)
}

pub(in crate::runner) struct PreparedOptimizerStep<'authority> {
    parameters: ParameterUpdate,
    optimizer: OptimizerStateAndLedger,
    source_optimizer_fingerprint: String,
    source_configuration_sha256: Option<String>,
    configuration: &'authority AdmittedConfiguration,
    initialization: &'authority InitializationRecord,
}

impl<'authority> PreparedOptimizerStep<'authority> {
    pub(in crate::runner) fn prepare(
        engine: &InitializedEngine,
        current: &OptimizerStateAndLedger,
        configuration: &'authority AdmittedConfiguration,
        gradients: &NativeOptimizerGradients,
        freeze: &OptimizerFreezeSelection,
        initialization: &'authority InitializationRecord,
    ) -> Result<Self, NativeOptimizerError> {
        Self::prepare_bound(
            engine,
            current,
            configuration,
            (gradients, &gradients.phase),
            freeze,
            initialization,
        )
    }

    pub(in crate::runner) fn prepare_bound(
        engine: &InitializedEngine,
        current: &OptimizerStateAndLedger,
        configuration: &'authority AdmittedConfiguration,
        (gradients, phase): (
            &dyn optimizer::OptimizerGradientSource,
            &super::optimizer_phase_identity::OptimizerPhaseIdentity,
        ),
        freeze: &OptimizerFreezeSelection,
        initialization: &'authority InitializationRecord,
    ) -> Result<Self, NativeOptimizerError> {
        if engine.model_configuration() != *configuration.model_configuration() {
            return Err(crate::engine::EngineStateError::ModelConfigurationMismatch.into());
        }
        phase.require_configuration(configuration)?;
        let plan = ParameterShapePlan::new(configuration.model_configuration());
        let policy = configuration.optimizer_configuration().ok_or(
            crate::configuration::ConfigurationError::Semantic(
                "optimizer transaction requires optimizer configuration",
            ),
        )?;
        require_live_optimizer(
            engine.parameter_registry(),
            current,
            configuration,
            initialization,
        )?;
        let source_optimizer_fingerprint =
            kamerton_host_optimizer::live_state_fingerprint("rust_educational", current);
        let generation = phase.next_generation(
            engine.parameter_registry(),
            &source_optimizer_fingerprint,
            initialization,
            freeze,
        )?;
        let transaction = NativeParameterTransaction::new(
            plan,
            engine.parameter_registry(),
            generation.as_str().to_owned(),
        )?;
        let source = RegistryParameterSource::new(engine.parameter_registry());
        let candidate = optimizer::apply_step(
            &plan,
            policy,
            OptimizerStepRequest::new(&source, gradients, current.optimizer_state(), freeze),
            Box::new(transaction),
        )?;
        let (source, state) = candidate.into_parts();
        let parameters = ParameterUpdate::prepare(
            engine,
            generation,
            completed_values(&plan, source.as_ref())?,
        )?;
        let optimizer =
            OptimizerStateAndLedger::new(state, current.neuron_reset_generation_ledger().clone());
        require_live_optimizer(
            parameters.parameters(),
            &optimizer,
            configuration,
            initialization,
        )?;
        Ok(Self {
            parameters,
            optimizer,
            source_optimizer_fingerprint,
            source_configuration_sha256: current
                .optimizer_state()
                .source_state_configuration_sha256()
                .map(str::to_owned),
            configuration,
            initialization,
        })
    }

    pub(in crate::runner) fn adopt(
        self,
        engine: &mut InitializedEngine,
        current: &mut OptimizerStateAndLedger,
    ) -> Result<(), NativeOptimizerError> {
        // Re-authenticate both live owners before either is changed. All work after engine adoption
        // is an infallible move, so failure cannot expose only one member of the pair.
        require_live_optimizer(
            engine.parameter_registry(),
            current,
            self.configuration,
            self.initialization,
        )?;
        if kamerton_host_optimizer::live_state_fingerprint("rust_educational", current)
            != self.source_optimizer_fingerprint
            || current
                .optimizer_state()
                .source_state_configuration_sha256()
                != self.source_configuration_sha256.as_deref()
        {
            return Err(OptimizerStepError::ParameterGenerationMismatch.into());
        }
        self.parameters.adopt(engine)?;
        *current = self.optimizer;
        Ok(())
    }
}

fn require_live_optimizer(
    parameters: &crate::engine::ParameterRegistry,
    optimizer: &OptimizerStateAndLedger,
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
) -> Result<(), NativeOptimizerError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(parameters);
    let bindings = OptimizerStateBindings::new(&plan, configuration, &source)
        .map_err(OptimizerStepError::from)?;
    optimizer::require_live_state(&bindings, optimizer, initialization)
        .map_err(OptimizerStepError::from)
        .map_err(Into::into)
}

pub(in crate::runner) fn dump_optimizer(
    parameters: &crate::engine::ParameterRegistry,
    optimizer: &OptimizerStateAndLedger,
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
) -> Result<OptimizerStateArtifactPayloads, NativeOptimizerError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(parameters);
    let bindings = OptimizerStateBindings::new(&plan, configuration, &source)
        .map_err(OptimizerStepError::from)?;
    optimizer::dump_state(&bindings, optimizer, initialization)
        .map_err(OptimizerStepError::from)
        .map_err(Into::into)
}
