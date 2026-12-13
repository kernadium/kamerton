//! Engine-owned parameter initialization, registries, and activation-cache lifecycle.

use crate::configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, ModelConfiguration,
};
use crate::kernels::EducationalExecutionProfile;

// Capabilities, parameter initialization, registries, state, updates and prediction.
mod capabilities;
mod error;
mod gradient_registry;
mod graph;
mod initialization;
mod parameter_update;
#[cfg(test)]
pub(crate) mod persistence_observation;
mod prediction;
mod registry;
mod reset_weights;
mod state;
#[cfg(test)]
mod when_engine_capabilities_are_queried_tests;
#[cfg(test)]
mod when_engine_state_is_projected_tests;
#[cfg(test)]
mod when_parameter_update_is_adopted_tests;
#[cfg(test)]
mod when_prediction_is_executed_tests;

mod graph_execution;

// Activation cache: retained forward values, their artifacts and authenticated restoration.
mod activation_cache;

mod diagnostics;

pub use activation_cache::cache_artifact::{dump_activation_cache, restore_activation_cache};
pub use activation_cache::cache_error::CacheArtifactError;
pub use activation_cache::{ActivationCache, ActivationCacheError};
pub use capabilities::{EducationalCapabilitySnapshot, EducationalDataTypeCapability};
pub use diagnostics::diagnostic_capture::capture_native_diagnostics;
pub use diagnostics::diagnostic_snapshot::{NativeDiagnosticMatrix, NativeDiagnosticSnapshot};
pub use error::ParameterInitializationError;
pub use gradient_registry::{GradientRegistry, GradientRegistryEntry};
pub use graph::{
    GraphBackwardResult, GraphExecutionError, GraphForwardResult, GraphInputGradient,
    GraphOutputView, GraphTarget, backward, backward_with_diagnostic_retention, forward,
};
pub(crate) use graph_execution::graph_loss::validate_target as validate_graph_target;
pub(crate) use parameter_update::ParameterUpdate;
pub use prediction::{GraphPrediction, ResidentPredictionInput, ResidentPredictionOwner, predict};
pub use registry::{
    ParameterGenerationId, ParameterGenerationIdError, ParameterRegistry, ParameterRegistryEntry,
};
pub use reset_weights::{NeuronResetWeights, materialize_neuron_reset_weights};
pub use state::{EngineStateArtifact, EngineStateDump, EngineStateError};

/// One initialized engine that privately owns its complete parameter generation and cache slot.
#[derive(Debug)]
pub struct InitializedEngine {
    parameter_registry: ParameterRegistry,
    activation_cache: Option<ActivationCache>,
    model_configuration: ModelConfiguration,
    forward_state: Option<graph_execution::graph_state::RetainedForwardState>,
}

impl InitializedEngine {
    /// Binds an already authenticated family registry to a fresh graph/cache owner.
    pub(crate) fn from_parameter_registry(
        model_configuration: ModelConfiguration,
        parameter_registry: ParameterRegistry,
    ) -> Self {
        Self {
            parameter_registry,
            model_configuration,
            activation_cache: None,
            forward_state: None,
        }
    }
    /// Consumes a private captured owner after the runner authenticates its historical authority.
    /// No parameter bytes are decoded again, and no retained graph state survives adoption.
    pub(crate) fn with_authenticated_generation(
        mut self,
        generation: ParameterGenerationId,
    ) -> Self {
        self.parameter_registry = self.parameter_registry.with_generation(generation);
        self.activation_cache = None;
        self.forward_state = None;
        self
    }

    /// Returns an immutable borrow of the complete canonical parameter registry.
    #[must_use]
    pub const fn parameter_registry(&self) -> &ParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the identity of the engine-owned parameter generation.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.parameter_registry.generation_id()
    }

    /// Returns an immutable borrow of the most recent training activation cache, when present.
    #[must_use]
    pub const fn activation_cache(&self) -> Option<&ActivationCache> {
        self.activation_cache.as_ref()
    }

    /// Returns the authenticated model value used to initialize this engine.
    #[must_use]
    pub const fn model_configuration(&self) -> ModelConfiguration {
        self.model_configuration
    }
}

/// Initializes one engine from an authenticated, semantically validated configuration.
///
/// Parameter materialization completes atomically before the engine owner is published. The new
/// owner starts with the complete registry and generation identity and no activation cache.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, or finite-value refusal without exposing a
/// partial registry or engine.
pub fn initialize(
    configuration: &AdmittedConfiguration,
    initialization_input: &AuthenticatedInitializationInput,
) -> Result<InitializedEngine, ParameterInitializationError> {
    if configuration.workload_configuration().is_some() {
        return Err(
            crate::configuration::ConfigurationError::Semantic("init has no workload").into(),
        );
    }
    let parameter_registry = initialization::initialize_parameters(
        configuration.model_configuration(),
        initialization_input.parameter_seed(),
    )?;
    Ok(InitializedEngine {
        parameter_registry,
        activation_cache: None,
        model_configuration: *configuration.model_configuration(),
        forward_state: None,
    })
}

/// Captures one authenticated bare parameter TensorPack for graph-only evaluation.
///
/// This boundary adopts the independently recomputed fingerprint as the graph-only generation.
/// It does not recover or claim a later training generation without its complete-state authority.
///
/// # Errors
///
/// Returns a typed byte, codec, inventory, shape, allocation or finite-value refusal before creating
/// an engine owner. No initialization seed, ambient state or regenerated parameters are used.
pub fn capture_parameters(
    configuration: &ModelConfiguration,
    bytes: &[u8],
    byte_count: u64,
    sha256: &str,
) -> Result<InitializedEngine, EngineStateError> {
    let parameter_registry =
        state::capture_parameter_state(configuration, bytes, byte_count, sha256)?;
    Ok(InitializedEngine {
        parameter_registry,
        activation_cache: None,
        model_configuration: *configuration,
        forward_state: None,
    })
}

/// Projects the complete engine-owned parameter registry into canonical TensorPack bytes.
///
/// # Errors
///
/// Returns a typed refusal before returning bytes when the live registry and validated
/// configuration disagree or complete encoding cannot be produced.
pub fn dump_state(
    engine: &InitializedEngine,
    configuration: &ModelConfiguration,
) -> Result<EngineStateDump, EngineStateError> {
    require_bound_model(engine, configuration)?;
    state::dump_parameter_state(configuration, &engine.parameter_registry)
}

/// Authenticates and atomically adopts one complete engine-owned parameter registry.
///
/// The active registry, cache, and retained forward state remain unchanged on every refusal.
/// Success invalidates both cached execution artifacts even when the loaded generation equals the
/// current generation.
///
/// # Errors
///
/// Requires the owner's bound model first, then refuses in byte-count, bounded-resource, complete-digest, canonical-format,
/// inventory, and independently recomputed parameter-fingerprint order. The authenticated native
/// checkpoint generation is preserved unchanged, never replaced by the content fingerprint.
pub fn load_state(
    engine: &mut InitializedEngine,
    configuration: &ModelConfiguration,
    bytes: &[u8],
    artifact: &EngineStateArtifact,
) -> Result<(), EngineStateError> {
    require_bound_model(engine, configuration)?;
    let candidate = state::load_parameter_state(configuration, bytes, artifact)?;
    engine.parameter_registry = candidate;
    engine.activation_cache = None;
    engine.forward_state = None;
    Ok(())
}

fn require_bound_model(
    engine: &InitializedEngine,
    model: &ModelConfiguration,
) -> Result<(), EngineStateError> {
    if &engine.model_configuration != model {
        return Err(EngineStateError::ModelConfigurationMismatch);
    }
    Ok(())
}

/// Reports only capability predicates proved by the Rust educational mechanism.
#[must_use]
pub fn query_capabilities(profile: EducationalExecutionProfile) -> EducationalCapabilitySnapshot {
    capabilities::query_educational_capabilities(profile)
}

#[cfg(test)]
mod when_an_engine_is_initialized {
    use std::error::Error;

    use super::initialize;
    use crate::configuration::{configuration_sha256, parse_configuration, validate_configuration};

    use crate::test_support::GRAPH_ONLY;

    #[test]
    fn should_publish_one_owner_with_complete_registry_generation_and_empty_cache()
    -> Result<(), Box<dyn Error>> {
        // Given: an authenticated tiny graph configuration whose admission is caller-owned.
        let mut payload = replace(GRAPH_ONLY, "\"batch_size\":4", "\"batch_size\":1");
        payload = replace(
            &payload,
            "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":\"mean_squared_error\"}",
            "\"workload_configuration\":null",
        );
        payload = replace(&payload, "\"block_count\":2", "\"block_count\":1");
        payload = replace(&payload, "\"input_width\":64", "\"input_width\":1");
        payload = replace(
            &payload,
            "\"intermediate_width\":170",
            "\"intermediate_width\":1",
        );
        payload = replace(&payload, "\"model_width\":64", "\"model_width\":1");
        payload = replace(&payload, "\"output_width\":64", "\"output_width\":1");
        let initialized_engine = {
            let digest = configuration_sha256(&payload);
            let parsed_configuration =
                parse_configuration(&payload, payload.len() as u64, &digest)?;
            let configuration = validate_configuration(parsed_configuration)?;

            // When: public initialization borrows the admitted configuration.
            initialize(
                &configuration,
                &crate::test_support::initialization_input(0x123)?,
            )?
        };

        // Then: the engine outlives that borrow and alone owns the complete initialized state.
        let names = initialized_engine
            .parameter_registry()
            .entries()
            .iter()
            .map(|entry| entry.canonical_name())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ]
        );
        assert_eq!(
            initialized_engine.parameter_generation_id(),
            initialized_engine.parameter_registry().generation_id()
        );
        assert!(initialized_engine.activation_cache().is_none());
        Ok(())
    }

    fn replace(source: &[u8], before: &str, after: &str) -> Vec<u8> {
        String::from_utf8_lossy(source)
            .replacen(before, after, 1)
            .into_bytes()
    }
}
