//! rust_cubecl-owned parameter initialization, device registry, and complete graph-forward lifecycle.

use std::sync::Arc;

use cubecl::prelude::Client;
use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, ConfigurationError, ModelConfiguration,
};

pub(crate) mod completion;
#[path = "engine/hip_compilation_inputs.rs"]
mod hip_compilation_inputs;
use hip_compilation_inputs::hip_compilation_inputs;

// Capabilities, storage witnesses and the shared engine test fixtures.
mod capabilities;
mod capability_witness;
#[cfg(test)]
pub(crate) mod test_support;

// Parameters: initialization, the device registry, checkpoint state, neuron reset and random addressing.
#[path = "engine/parameters/error.rs"]
mod error;
#[path = "engine/parameters/initialization.rs"]
mod initialization;
#[path = "engine/parameters/initialization_fixture.rs"]
mod initialization_fixture;
#[path = "engine/parameters/neuron_reset.rs"]
mod neuron_reset;
#[path = "engine/parameters/random.rs"]
mod random;
#[path = "engine/parameters/registry.rs"]
mod registry;
#[path = "engine/parameters/state.rs"]
mod state;
#[path = "engine/parameters/state_error.rs"]
mod state_error;
#[cfg(test)]
#[path = "engine/parameters/when_configuration_ownership_is_exercised_tests.rs"]
mod when_configuration_ownership_is_exercised_tests;
#[cfg(test)]
#[path = "engine/parameters/when_engine_initialization_is_exercised_tests.rs"]
mod when_engine_initialization_is_exercised_tests;
#[cfg(test)]
#[path = "engine/parameters/when_engine_state_is_projected_tests.rs"]
mod when_engine_state_is_projected_tests;
#[cfg(all(test, feature = "hip"))]
#[path = "engine/parameters/when_hip_state_is_loaded_tests.rs"]
mod when_hip_state_is_loaded_tests;
#[cfg(test)]
#[path = "engine/parameters/when_neuron_reset_is_addressed_tests.rs"]
mod when_neuron_reset_is_addressed_tests;
#[cfg(test)]
#[path = "engine/parameters/when_parameter_generation_is_separated_tests.rs"]
mod when_parameter_generation_is_separated_tests;

// Graph execution: forward, loss and backward over resident device tensors, with their storage and gradients.
#[path = "engine/graph/backward.rs"]
mod backward;
#[path = "engine/graph/backward_error.rs"]
mod backward_error;
#[cfg(test)]
#[path = "engine/graph/bfloat16_graph_assertions.rs"]
mod bfloat16_graph_assertions;
#[path = "engine/graph/forward.rs"]
mod forward;
#[path = "engine/graph/forward_error.rs"]
mod forward_error;
#[path = "engine/graph/forward_state.rs"]
mod forward_state;
#[path = "engine/graph/gradient_registry.rs"]
mod gradient_registry;
#[path = "engine/graph/graph_storage.rs"]
mod graph_storage;
#[cfg(test)]
#[path = "engine/graph/graph_storage_assertions.rs"]
mod graph_storage_assertions;
#[path = "engine/graph/resident_prediction.rs"]
mod resident_prediction;
#[cfg(test)]
#[path = "engine/graph/when_bfloat16_graph_storage_is_executed_tests.rs"]
mod when_bfloat16_graph_storage_is_executed_tests;
#[cfg(test)]
#[path = "engine/graph/when_engine_forward_is_exercised_tests.rs"]
mod when_engine_forward_is_exercised_tests;
#[cfg(test)]
#[path = "engine/graph/when_graph_backward_is_executed_tests.rs"]
mod when_graph_backward_is_executed_tests;

// Activation cache: retained forward values, their codec, inventory and export.
#[path = "engine/activation_cache/activation_cache.rs"]
mod activation_cache;
#[path = "engine/activation_cache/activation_cache_codec.rs"]
mod activation_cache_codec;
#[path = "engine/activation_cache/activation_cache_error.rs"]
mod activation_cache_error;
#[path = "engine/activation_cache/activation_cache_export.rs"]
mod activation_cache_export;
#[path = "engine/activation_cache/activation_cache_inventory.rs"]
pub(crate) mod activation_cache_inventory;
#[cfg(test)]
#[path = "engine/activation_cache/when_activation_cache_is_restored_tests.rs"]
mod when_activation_cache_is_restored_tests;

// Diagnostics: explicit readback of retained forward values and opt-in reverse retention.
#[path = "engine/diagnostics/diagnostic_readback.rs"]
mod diagnostic_readback;
#[path = "engine/diagnostics/reverse_diagnostic.rs"]
mod reverse_diagnostic;
#[cfg(test)]
#[path = "engine/diagnostics/when_reverse_diagnostics_are_retained_tests.rs"]
mod when_reverse_diagnostics_are_retained_tests;

// Optimizer state tests and their test support.
#[cfg(test)]
#[path = "engine/optimizer/optimizer_reset_assertions.rs"]
mod optimizer_reset_assertions;
#[cfg(test)]
#[path = "engine/optimizer/optimizer_reset_test_support.rs"]
pub(crate) mod optimizer_reset_test_support;
#[cfg(test)]
#[path = "engine/optimizer/optimizer_step_readback.rs"]
mod optimizer_step_readback;
#[cfg(test)]
#[path = "engine/optimizer/when_fresh_optimizer_lineage_is_projected_tests.rs"]
mod when_fresh_optimizer_lineage_is_projected_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_hybrid_optimizer_state_is_created_tests.rs"]
mod when_hybrid_optimizer_state_is_created_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_compatibility_is_admitted_tests.rs"]
mod when_optimizer_compatibility_is_admitted_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_state_is_created_tests.rs"]
mod when_optimizer_state_is_created_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_state_is_dumped_tests.rs"]
mod when_optimizer_state_is_dumped_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_state_is_loaded_tests.rs"]
mod when_optimizer_state_is_loaded_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_state_is_reset_tests.rs"]
mod when_optimizer_state_is_reset_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_step_boundary_is_exercised_tests.rs"]
mod when_optimizer_step_boundary_is_exercised_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_optimizer_step_is_applied_tests.rs"]
mod when_optimizer_step_is_applied_tests;
#[cfg(test)]
#[path = "engine/optimizer/when_resident_update_is_nonfinite_tests.rs"]
mod when_resident_update_is_nonfinite_tests;

pub use activation_cache::CubeClActivationCache;
pub use activation_cache_codec::restore_activation_cache;
pub use activation_cache_error::CubeClActivationCacheError;
pub use activation_cache_export::export_activation_cache;
pub(crate) use backward::backward_with_diagnostics;
pub(crate) use backward::{
    CubeClDeferredBackward, CubeClResidentLoss, backward_resident, backward_resident_deferred,
};
pub use backward::{CubeClGraphBackwardResult, CubeClGraphTarget, backward, evaluate_loss};
pub use backward_error::CubeClGraphBackwardError;
pub use capabilities::{
    CubeClCapabilityError, CubeClCapabilitySnapshot, CubeClDataTypeCapability, CubeClRuntimeRoute,
    CubeClRuntimeTopology,
};
pub use capability_witness::CubeClStorageWitness;
pub(crate) use diagnostic_readback::{
    CubeClDiagnosticGraphReadback, CubeClDiagnosticGraphReadbackError,
    CubeClDiagnosticMatrixReadback, materialize_diagnostic_graph, materialize_diagnostic_reverse,
};
pub use error::CubeClParameterInitializationError;
pub(crate) use forward::forward_resident;
pub use forward::{CubeClGraphForwardResult, forward};
pub use forward_error::CubeClGraphForwardError;
pub use gradient_registry::{CubeClGradientRegistry, CubeClGradientRegistryEntry};
pub(crate) use initialization_fixture::materialize_initial_parameters;
pub use neuron_reset::{CubeClNeuronResetWeights, materialize_neuron_reset_weights};
pub use registry::{
    CubeClParameterGenerationId, CubeClParameterRegistry, CubeClParameterRegistryEntry,
};
pub(crate) use registry::{HostParameter, fingerprint};
pub use resident_prediction::{CubeClResidentPredictionOwner, CubeClResidentPredictionResult};
pub(crate) use state::decode_parameter_tensorpack;
pub(crate) use state::materialize_diagnostic_parameters;
pub use state::{CubeClEngineStateArtifact, CubeClEngineStateDump};
pub use state_error::CubeClEngineStateError;

/// One initialized rust_cubecl owner with an immutable device generation and one-use forward cache slot.
///
/// This source candidate remains unregistered and arithmetic-unattested.
pub struct InitializedCubeClEngine {
    client: Client,
    completion: completion::CubeClCompletionSlot,
    parameter_registry: CubeClParameterRegistry,
    model_configuration: ModelConfiguration,
    graph_storage: graph_storage::GraphStorageDataType,
    activation_cache: Option<CubeClActivationCache>,
    forward_state: Option<Arc<forward_state::ForwardState>>,
}

impl InitializedCubeClEngine {
    pub(crate) const fn client(&self) -> &Client {
        &self.client
    }

    pub(crate) const fn completion(&self) -> &completion::CubeClCompletionSlot {
        &self.completion
    }

    #[cfg(test)]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: Arc<dyn completion::CubeClCompletionPrimitive>,
    ) {
        self.completion = completion::CubeClCompletionSlot::from_primitive(primitive);
    }

    /// Returns an immutable borrow of the complete canonical device parameter registry.
    #[must_use]
    pub const fn parameter_registry(&self) -> &CubeClParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the identity of the engine-owned parameter generation.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &CubeClParameterGenerationId {
        self.parameter_registry.generation_id()
    }

    /// Returns the known content fingerprint, absent after a resident optimizer update.
    /// `dump_state` recomputes the exact fingerprint independently at the publication boundary.
    #[must_use]
    pub const fn parameter_fingerprint(&self) -> Option<&CubeClParameterGenerationId> {
        self.parameter_registry.parameter_fingerprint()
    }

    /// Returns the authenticated model value used to initialize this engine.
    #[must_use]
    pub const fn model_configuration(&self) -> ModelConfiguration {
        self.model_configuration
    }

    /// Returns the most recent unconsumed graph-forward cache, when present.
    #[must_use]
    pub const fn activation_cache(&self) -> Option<&CubeClActivationCache> {
        self.activation_cache.as_ref()
    }

    pub(crate) fn adopt_parameter_registry(&mut self, parameter_registry: CubeClParameterRegistry) {
        self.parameter_registry = parameter_registry;
        self.activation_cache = None;
        self.forward_state = None;
    }
}

/// Initializes one rust_cubecl engine from an authenticated, semantically validated configuration.
///
/// All host values and the complete generation fingerprint are prepared privately before any
/// runtime allocation. Every canonical parameter is then uploaded to a fresh runtime allocation,
/// and synchronization must succeed before the engine owner is published. No ambient generator,
/// partial registry, activation cache, registration, attestation, or backend-admission claim is
/// made.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, finite-value, or runtime refusal without
/// exposing a partial registry or engine.
pub fn initialize(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    initialization_input: &AuthenticatedInitializationInput,
) -> Result<InitializedCubeClEngine, CubeClParameterInitializationError> {
    if configuration.workload_configuration().is_some() {
        return Err(ConfigurationError::Semantic(
            "initialization requires null workload_configuration",
        )
        .into());
    }
    hip_compilation_inputs(device)
        .map_err(|detail| CubeClParameterInitializationError::Runtime { detail })?;
    let client = device.client();
    let parameter_registry = initialization::initialize_parameters(
        &client,
        configuration.model_configuration(),
        initialization_input.parameter_seed(),
    )?;
    let graph_storage =
        graph_storage::GraphStorageDataType::for_graph(configuration.execution_configuration());
    Ok(InitializedCubeClEngine {
        client,
        completion: completion::CubeClCompletionSlot::default(),
        parameter_registry,
        model_configuration: *configuration.model_configuration(),
        graph_storage,
        activation_cache: None,
        forward_state: None,
    })
}

/// Captures one authenticated graph-only parameter TensorPack as a fresh rust_cubecl engine owner.
///
/// The parameter generation is the decoded content fingerprint, PROTOCOL-001's graph-only
/// byte-fingerprint convention; no checkpoint or training generation is claimed. Every parameter
/// is uploaded to fresh runtime storage and synchronized before the owner is returned.
///
/// # Errors
///
/// Returns a typed byte-count, bounded-resource, digest, canonical-format, inventory,
/// finite-value, upload, or synchronization refusal without exposing a partial registry.
pub fn capture_parameters(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    bytes: &[u8],
    byte_count: u64,
    sha256: &str,
) -> Result<InitializedCubeClEngine, CubeClEngineStateError> {
    capture(device, configuration, (bytes, byte_count, sha256), None)
}

/// Captures one authenticated later-training parameter TensorPack under its adopted generation.
///
/// The caller has authenticated `generation` for exactly these bytes through PROTOCOL-001's
/// generation authority; the content fingerprint is recomputed independently and kept beside it,
/// never substituted for it.
///
/// # Errors
///
/// Returns the same typed refusals as [`capture_parameters`] without exposing a partial registry.
pub fn capture_training_parameters(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    (bytes, byte_count, sha256): (&[u8], u64, &str),
    generation: CubeClParameterGenerationId,
) -> Result<InitializedCubeClEngine, CubeClEngineStateError> {
    capture(
        device,
        configuration,
        (bytes, byte_count, sha256),
        Some(generation),
    )
}

fn capture(
    device: &cubecl::Device,
    configuration: &AdmittedConfiguration,
    artifact: (&[u8], u64, &str),
    adopted: Option<CubeClParameterGenerationId>,
) -> Result<InitializedCubeClEngine, CubeClEngineStateError> {
    hip_compilation_inputs(device)
        .map_err(|detail| CubeClParameterInitializationError::Runtime { detail })
        .map_err(CubeClEngineStateError::from)?;
    let client = device.client();
    let model_configuration = *configuration.model_configuration();
    let parameter_registry =
        state::capture_parameter_state(&client, &model_configuration, artifact, adopted)?;
    let graph_storage =
        graph_storage::GraphStorageDataType::for_graph(configuration.execution_configuration());
    Ok(InitializedCubeClEngine {
        client,
        completion: completion::CubeClCompletionSlot::default(),
        parameter_registry,
        model_configuration,
        graph_storage,
        activation_cache: None,
        forward_state: None,
    })
}

/// Uploads one authenticated gradient-snapshot TensorPack as a complete gradient generation bound
/// to this engine's current parameter generation.
///
/// The caller has authenticated, through the snapshot's producer report, that these gradients
/// were produced from exactly the engine's generation and parameter content. Every record must
/// be a finite binary32 tensor named and shaped by the model's parameter plan; nothing is
/// substituted, dropped, clipped or recomputed.
///
/// # Errors
///
/// Returns a typed byte-count, bounded-resource, digest, canonical-format, inventory,
/// finite-value or upload refusal without exposing a partial gradient registry.
pub fn adopt_gradient_snapshot(
    engine: &InitializedCubeClEngine,
    artifact: (&[u8], u64, &str),
) -> Result<CubeClGradientRegistry, CubeClEngineStateError> {
    let gradients = decode_parameter_tensorpack(&engine.model_configuration, artifact)?;
    let registry =
        CubeClGradientRegistry::from_host(&engine.client, &engine.parameter_registry, gradients)?;
    engine
        .client
        .flush()
        .map_err(|error| CubeClEngineStateError::Runtime {
            operation: "gradient snapshot upload synchronization",
            detail: error.to_string(),
        })?;
    Ok(registry)
}

/// Materializes the complete device parameter registry at an explicit checkpoint boundary.
///
/// This operation performs one full host readback of every parameter. It is checkpoint
/// materialization, not an implicit per-operator fallback. The returned TensorPack is published
/// only after a complete authenticated reread reproduces the live parameter-generation identity.
///
/// # Errors
///
/// Returns a typed inventory, runtime-readback, finite-value, encoding, reread, or generation
/// refusal without returning partial checkpoint bytes.
pub fn dump_state(
    engine: &InitializedCubeClEngine,
) -> Result<CubeClEngineStateDump, CubeClEngineStateError> {
    state::dump_parameter_state(engine)
}

/// Authenticates, uploads, synchronizes, and atomically adopts one complete parameter checkpoint.
///
/// The active registry, activation cache, and retained forward state remain unchanged on every
/// refusal. Success invalidates both execution artifacts even when the loaded generation equals
/// the current generation.
///
/// # Errors
///
/// Returns a typed refusal in byte-count, bounded-resource, complete-digest, canonical-format,
/// inventory, generation, upload, and synchronization order.
pub fn load_state(
    engine: &mut InitializedCubeClEngine,
    bytes: &[u8],
    artifact: &CubeClEngineStateArtifact,
) -> Result<(), CubeClEngineStateError> {
    state::load_parameter_state(engine, bytes, artifact)
}

/// Queries facts from one live CubeCL runtime/device and executes rust_cubecl's storage witnesses there.
///
/// A dtype is present only when its witness, rust_cubecl's own residual store executed on this device,
/// returns every known answer; the runtime's own type registration is reported beside it. The
/// query never infers a library, native-matrix, vector or shared-memory route, and never makes a
/// registration or admission claim.
///
/// # Errors
///
/// Returns a typed refusal when the device cannot be opened, the runtime route is not reviewed,
/// or the runtime supplies missing, contradictory, or invalid device properties.
pub fn query_capabilities(
    device: &cubecl::Device,
) -> Result<CubeClCapabilitySnapshot, CubeClCapabilityError>
where
    cubecl::Device: std::panic::RefUnwindSafe,
{
    capabilities::query_runtime_capabilities(device)
}
