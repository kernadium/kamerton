//! Engine-owned complete parameter candidates; runner coordinates sibling optimizer adoption.

use crate::configuration::{ModelConfiguration, ParameterShapePlan};

use super::{
    EngineStateError, InitializedEngine, ParameterGenerationId, ParameterInitializationError,
    ParameterRegistry, ParameterRegistryEntry,
};

pub(crate) struct ParameterUpdate {
    model: ModelConfiguration,
    source_generation: ParameterGenerationId,
    source_fingerprint: String,
    parameters: ParameterRegistry,
}

impl ParameterUpdate {
    pub(crate) fn prepare(
        engine: &InitializedEngine,
        generation: ParameterGenerationId,
        values: Vec<Vec<f32>>,
    ) -> Result<Self, EngineStateError> {
        let plan = ParameterShapePlan::new(&engine.model_configuration);
        if u64::try_from(values.len()).ok() != Some(plan.parameter_count()) {
            return Err(EngineStateError::ParameterInventoryMismatch);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(values.len())
            .map_err(|_| ParameterInitializationError::AllocationFailed)?;
        for (index, values) in values.into_iter().enumerate() {
            let ordinal =
                u64::try_from(index).map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
            entries.push(ParameterRegistryEntry::new(
                plan.descriptor(ordinal)?,
                values,
            )?);
        }
        let parameters = ParameterRegistry::new(entries).with_generation(generation);
        if parameters.generation_id() == engine.parameter_generation_id()
            || parameters.generation_id() == parameters.parameter_fingerprint_sha256()
        {
            return Err(EngineStateError::ParameterGenerationMismatch);
        }
        Ok(Self {
            model: engine.model_configuration,
            source_generation: engine.parameter_registry.generation_identity().clone(),
            source_fingerprint: engine
                .parameter_registry
                .parameter_fingerprint_sha256()
                .to_owned(),
            parameters,
        })
    }

    pub(crate) const fn parameters(&self) -> &ParameterRegistry {
        &self.parameters
    }

    pub(crate) fn capture(&self) -> Result<super::EngineStateDump, EngineStateError> {
        super::state::dump_parameter_state(&self.model, &self.parameters)
    }

    pub(crate) fn adopt(self, engine: &mut InitializedEngine) -> Result<(), EngineStateError> {
        if engine.model_configuration != self.model {
            return Err(EngineStateError::ModelConfigurationMismatch);
        }
        if engine.parameter_registry.generation_identity() != &self.source_generation {
            return Err(EngineStateError::ParameterGenerationMismatch);
        }
        if engine.parameter_registry.parameter_fingerprint_sha256() != self.source_fingerprint {
            return Err(EngineStateError::ParameterFingerprintMismatch);
        }
        engine.parameter_registry = self.parameters;
        engine.activation_cache = None;
        engine.forward_state = None;
        Ok(())
    }
}
