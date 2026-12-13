// Keep the engine-owned runtime selector with its state rather than move it into prediction
// solely for the 450-line budget; owner=Rust family
//! rust_burn-owned model initialization and immutable Burn parameter registry.

use burn::tensor::Device;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
use kamerton_configuration::AdmittedConfiguration;
use kamerton_configuration::{ExecutionConfiguration, ModelConfiguration};

#[cfg(test)]
use crate::graph_support::cpu_autodiff_device;

// Shared operations (projection, SwiGLU, cached primitives), runtime selection, Boolean status
// readback, the independent manual reference and the engine initialization tests.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod boolean_status;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod cached_primitives;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod completion;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub(crate) mod manual_reference;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod projection;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod runtime;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod swiglu;
#[cfg(test)]
#[path = "engine/tests.rs"]
mod when_engine_initialization_is_exercised_tests;

// Parameters: initialization, random addressing, the registry, readback and checkpoint state.
#[path = "engine/parameters/error.rs"]
mod error;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "engine/parameters/initial_parameter_checkpoint.rs"]
mod initial_parameter_checkpoint;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "engine/parameters/initialization.rs"]
mod initialization;
#[path = "engine/parameters/parameter_readback.rs"]
mod parameter_readback;
#[path = "engine/parameters/registry.rs"]
mod registry;
#[path = "engine/parameters/state.rs"]
mod state;
#[path = "engine/parameters/state_error.rs"]
mod state_error;
#[cfg(test)]
#[path = "engine/parameters/when_engine_state_is_dumped_tests.rs"]
mod when_engine_state_is_dumped_tests;
#[cfg(test)]
#[path = "engine/parameters/when_parameter_generation_is_initialized_tests.rs"]
mod when_parameter_generation_is_initialized_tests;

// Capabilities: engine-owned live snapshots and the executed ordinary-route witnesses.
#[cfg(test)]
#[path = "engine/capability/capabilities.rs"]
mod capabilities;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[path = "engine/capability/capability_observation.rs"]
pub(crate) mod capability_observation;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/capability/ordinary_capabilities.rs"]
mod ordinary_capabilities;
#[cfg(test)]
#[path = "engine/capability/when_engine_capabilities_are_queried_tests.rs"]
mod when_engine_capabilities_are_queried_tests;

// Graph execution: forward, backward, prediction, retained tapes and graph witnesses.
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/graph_execution/activation_cache_tape.rs"]
mod activation_cache_tape;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/graph_execution/diagnostic_tape.rs"]
pub(crate) mod diagnostic_tape;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/graph_execution/graph_backward.rs"]
mod graph_backward;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/graph_execution/graph_forward.rs"]
mod graph_forward;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/graph_execution/prediction.rs"]
mod prediction;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "engine/graph_execution/when_complete_scalar_equations_are_executed_tests.rs"]
mod when_complete_scalar_equations_are_executed_tests;
#[cfg(all(test, feature = "cpu"))]
#[path = "engine/graph_execution/when_cpu_graph_is_executed_tests.rs"]
pub(crate) mod when_cpu_graph_is_executed_tests;
#[cfg(all(test, feature = "rocm"))]
#[path = "engine/graph_execution/when_graph_backward_is_executed_tests.rs"]
mod when_graph_backward_is_executed_tests;
#[cfg(all(test, feature = "rocm"))]
#[path = "engine/graph_execution/graph_forward_tests.rs"]
mod when_graph_forward_is_exercised_tests;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "engine/graph_execution/when_logical_store_boundaries_are_executed_tests.rs"]
mod when_logical_store_boundaries_are_executed_tests;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "engine/graph_execution/when_production_bfloat16_cast_is_executed_tests.rs"]
mod when_production_bfloat16_cast_is_executed_tests;

// Training segments: the resident bfloat16 RMSNorm, projection and residual-block witnesses.
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "engine/training/projection_training.rs"]
mod projection_training;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "engine/training/residual_block_training.rs"]
mod residual_block_training;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "engine/training/rms_norm_training.rs"]
mod rms_norm_training;
#[cfg(all(test, feature = "rocm"))]
#[path = "engine/training/projection_training_tests.rs"]
mod when_projection_training_is_exercised_tests;
#[cfg(all(test, feature = "rocm"))]
#[path = "engine/training/residual_block_training_tests.rs"]
mod when_residual_block_training_is_exercised_tests;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use capability_observation::{BurnCapabilityWitness, BurnExecutedCapabilityObservation};
#[cfg(all(test, feature = "cpu"))]
pub(crate) use initial_parameter_checkpoint::detected_initialization_failure;
#[cfg(any(feature = "cpu", feature = "rocm", test))]
pub(crate) use initial_parameter_checkpoint::materialize_initial_parameters;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use kamerton_host_parameters::{effective_scale, multiply32};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use ordinary_capabilities::{
    query_capability_evidence_for_backend, query_capability_evidence_unregistered,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use prediction::{BurnResidentPredictionError, BurnResidentPredictionOwner};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use runtime::{initialize_cpu_unregistered, initialize_selected_unregistered};

#[cfg(test)]
pub use capabilities::{BurnCapabilityRoute, BurnCapabilitySnapshot, BurnDataTypeCapability};
pub use error::BurnParameterInitializationError;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use error::BurnParameterLookupError;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use graph_backward::import_gradients;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use graph_backward::{
    BurnGradientRegistry, BurnGradientRegistryEntry, BurnGraphBackwardError,
    BurnGraphBackwardResult, BurnGraphTarget, backward,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_backward::{BurnGradientSourceError, BurnResidentGradientSource};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_backward::{BurnResidentLoss, backward_resident, backward_resident_deferred};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_forward::forward_without_retention;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_forward::retained::RankedTensor;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use graph_forward::{
    ActivationCacheError, BurnActivationCache, BurnGraphForwardError, BurnGraphForwardResult,
    export_activation_cache, forward, forward_with_cache_retention,
    forward_with_diagnostic_retention,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_forward::{
    BurnForwardSnapshotAuthority, BurnResidentForwardResult, ForwardAuthority, forward_resident,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use graph_forward::{
    evaluate_retained_loss, restore_activation_cache, validate_activation_cache_records,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use parameter_readback::{BurnParameterReadbackError, binary32_payload};
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub use projection_training::{
    BurnProjectionTrainingError, BurnProjectionTrainingResult,
    execute_first_block_projections_bf16_training_unregistered,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use registry::BurnResidentParameterRegistryError;
pub use registry::{BurnParameterGenerationId, BurnParameterRegistry, BurnParameterRegistryEntry};
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub use residual_block_training::{
    BurnResidualBlockTrainingError, BurnResidualBlockTrainingResult,
    execute_first_residual_block_bf16_training_unregistered,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use rms_norm_training::BurnRmsNormTrainingError;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
pub use rms_norm_training::{
    BurnRmsNormTrainingResult, execute_first_block_rms_norm_bf16_training_unregistered,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use state::capture_parameters;
pub use state::{BurnEngineStateArtifact, BurnEngineStateDump};
pub use state_error::BurnEngineStateError;

#[cfg(any(feature = "cpu", feature = "rocm", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BurnRuntimeRoute {
    #[cfg(any(feature = "cpu", test))]
    HostFlex,
    #[cfg(feature = "rocm")]
    Rocm,
}

/// One initialized rust_burn model with a complete immutable Burn parameter generation.
///
/// This source candidate remains unregistered and unattested. Each selected-runtime owner has at most one
/// generation- and batch-bound forward tape/cache. It owns no gradient registry, optimizer state,
/// runner lifecycle, or admitted execution route.
#[derive(Debug)]
pub struct InitializedBurnEngine {
    #[cfg(feature = "rocm")]
    bfloat16_route: projection::bfloat16_route::Bfloat16Route,
    parameter_registry: BurnParameterRegistry,
    configuration_sha256: String,
    model_configuration: ModelConfiguration,
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    workload_configuration: Option<kamerton_configuration::WorkloadConfiguration>,
    execution_configuration: ExecutionConfiguration,
    device: Device,
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    runtime_route: BurnRuntimeRoute,
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    forward_state: Option<graph_forward::RetainedForwardState>,
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    prediction_parameters: Option<prediction::PreparedPredictionParameters>,
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    completion: completion::BurnCompletionSlot,
}

impl InitializedBurnEngine {
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn complete_transaction(
        &self,
        transaction: burn::tensor::Transaction,
    ) -> Result<Vec<burn::tensor::TensorData>, burn::tensor::ExecutionError> {
        self.completion.complete_transaction(transaction)
    }

    #[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn completion::BurnCompletionPrimitive>,
    ) {
        self.completion = completion::BurnCompletionSlot::from_primitive(primitive);
    }
    /// Prepared owners reuse their actual counter; ordinary graphs retain their selected route.
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    fn projection_context(&self) -> projection::ProjectionContext {
        if let Some(prepared) = &self.prediction_parameters {
            return prepared.projection_context.clone();
        }
        #[cfg(feature = "rocm")]
        {
            projection::ProjectionContext::for_route(self.bfloat16_route)
        }
        #[cfg(not(feature = "rocm"))]
        {
            projection::ProjectionContext::default()
        }
    }

    #[cfg(all(test, feature = "rocm"))]
    fn select_exact_wiring_route(&mut self) {
        assert!(
            self.forward_state.is_none(),
            "wiring route must be selected before forward"
        );
        self.bfloat16_route = projection::bfloat16_route::Bfloat16Route::ExactWiring;
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    fn require_workload(
        &self,
    ) -> Result<kamerton_configuration::WorkloadConfiguration, BurnRmsNormTrainingError> {
        self.workload_configuration
            .ok_or(BurnRmsNormTrainingError::MissingWorkload)
    }

    /// Returns an immutable borrow of the complete canonical Burn parameter registry.
    #[must_use]
    pub const fn parameter_registry(&self) -> &BurnParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the identity of the engine-owned parameter generation.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        self.parameter_registry.generation_id()
    }

    /// Returns the exact configuration identity authenticated during initialization.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the authenticated model value used to initialize this owner.
    #[must_use]
    pub const fn model_configuration(&self) -> ModelConfiguration {
        self.model_configuration
    }

    /// Returns the authenticated source execution configuration retained by this owner.
    ///
    /// The unregistered ROCm constructor selects its candidate runtime explicitly; it does not
    /// reinterpret these fields as an operative engine, backend, provider, or device registration.
    #[must_use]
    pub const fn execution_configuration(&self) -> &ExecutionConfiguration {
        &self.execution_configuration
    }

    /// Returns the most recent unconsumed selected-backend graph-forward cache, when present.
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    #[must_use]
    pub fn activation_cache(&self) -> Option<&BurnActivationCache> {
        self.forward_state.as_ref().map(|state| state.cache())
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn diagnostic_tape(
        &self,
    ) -> Option<(&diagnostic_tape::DiagnosticTape, &BurnActivationCache)> {
        let retained = self.forward_state.as_ref()?;
        Some((retained.diagnostic_tape()?, retained.cache()))
    }

    pub(crate) const fn device(&self) -> &Device {
        &self.device
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn compute_dtype(&self) -> burn::tensor::FloatDType {
        match self.execution_configuration.compute_data_type() {
            kamerton_configuration::NumericDataType::Bfloat16 => burn::tensor::FloatDType::BF16,
            kamerton_configuration::NumericDataType::Float32 => burn::tensor::FloatDType::F32,
            kamerton_configuration::NumericDataType::Float16 => burn::tensor::FloatDType::F16,
            kamerton_configuration::NumericDataType::Float64 => burn::tensor::FloatDType::F64,
        }
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn uses_rocm_runtime(&self) -> bool {
        #[cfg(feature = "rocm")]
        {
            self.runtime_route == BurnRuntimeRoute::Rocm
        }
        #[cfg(not(feature = "rocm"))]
        {
            false
        }
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn uses_selected_runtime(&self) -> bool {
        match self.runtime_route {
            #[cfg(feature = "rocm")]
            BurnRuntimeRoute::Rocm => self.execution_configuration.backend_id() == "burn_rocm",
            #[cfg(any(feature = "cpu", test))]
            BurnRuntimeRoute::HostFlex => {
                cfg!(feature = "cpu") && self.execution_configuration.backend_id() == "burn_flex"
            }
        }
    }

    pub(crate) fn adopt_parameter_registry(&mut self, registry: BurnParameterRegistry) {
        self.parameter_registry = registry;
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        {
            self.prediction_parameters = None;
            self.invalidate_activation_cache();
        }
    }

    #[cfg(any(feature = "cpu", feature = "rocm"))]
    pub(crate) fn invalidate_activation_cache(&mut self) {
        self.forward_state = None;
    }
}

/// Test-only host storage owner for native upload/readback boundary controls.
///
/// Complete host values and their generation fingerprint are prepared before fresh eager Flex
/// autodiff tensors are adopted. The returned owner therefore outlives the borrowed admitted
/// configuration and exposes no partial registry. This does not claim a device-resident GPU route.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, or finite-value refusal before publishing
/// an owner.
#[cfg(test)]
pub(crate) fn initialize(
    configuration: &AdmittedConfiguration,
    initialization_input: &kamerton_configuration::AuthenticatedInitializationInput,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    let device = cpu_autodiff_device();
    initialize_on_device(
        configuration,
        initialization_input.parameter_seed(),
        &device,
        BurnRuntimeRoute::HostFlex,
    )
}

/// Materializes the complete engine-owned parameter registry at an explicit checkpoint boundary.
///
/// This operation executes one Burn transaction for the complete registry. It removes autodiff
/// ownership from readback clones, leaving the live tensors and any retained graph untouched. The
/// returned TensorPack is exposed only after a bounded authenticated reread derives its canonical
/// content-generation identity. The live engine retains its separate resident-lineage identity.
/// This is not an implicit training-path host transfer or artifact publication operation.
///
/// # Errors
///
/// Returns a typed inventory, transaction, dtype/shape, finite-value, encoding, reread, or
/// generation refusal without returning partial checkpoint bytes.
pub fn dump_state(
    engine: &InitializedBurnEngine,
) -> Result<BurnEngineStateDump, BurnEngineStateError> {
    state::dump_parameter_state(engine)
}

/// Authenticates, uploads, synchronizes, and atomically adopts one complete parameter checkpoint.
///
/// The current registry and retained forward authority remain unchanged on every refusal. A
/// successful adoption invalidates the old tape/cache even when the checkpoint has the same
/// generation identity. Complete parameter payload transfer occurs only at this explicit
/// checkpoint boundary.
///
/// # Errors
///
/// Returns a typed refusal in byte-count, bounded-resource, digest, canonical-format, inventory,
/// generation, upload, and candidate-readback order without exposing or adopting partial state.
pub fn load_state(
    engine: &mut InitializedBurnEngine,
    bytes: &[u8],
    artifact: &BurnEngineStateArtifact,
) -> Result<(), BurnEngineStateError> {
    state::load_parameter_state(engine, bytes, artifact)
}

/// Reports only live backend facts and implemented rust_burn routes for an initialized owner.
///
/// The returned source snapshot is not a protocol capability result, registry entry, provider
/// admission, or attestation. In particular, backend dtype support and hardware availability do
/// not imply that rust_burn implements or selects a complete training route for that dtype.
#[must_use]
#[cfg(test)]
pub fn query_capabilities(engine: &InitializedBurnEngine) -> BurnCapabilitySnapshot {
    capabilities::query_burn_capabilities(engine)
}

#[cfg(feature = "rocm")]
pub use runtime::initialize_rocm_unregistered;

#[cfg(any(feature = "cpu", feature = "rocm", test))]
fn initialize_on_device(
    configuration: &AdmittedConfiguration,
    parameter_seed: u64,
    device: &Device,
    runtime_route: BurnRuntimeRoute,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    let parameter_registry = initialization::initialize_parameters(
        device,
        configuration.model_configuration(),
        parameter_seed,
    )?;
    from_registry(configuration, parameter_registry, device, runtime_route)
}

#[cfg(any(feature = "cpu", feature = "rocm", test))]
fn from_registry(
    configuration: &AdmittedConfiguration,
    parameter_registry: BurnParameterRegistry,
    device: &Device,
    runtime_route: BurnRuntimeRoute,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    let _ = runtime_route;
    let configuration_sha256 = copy_text(configuration.configuration_sha256())?;
    Ok(InitializedBurnEngine {
        #[cfg(feature = "rocm")]
        bfloat16_route: projection::bfloat16_route::Bfloat16Route::default(),
        parameter_registry,
        configuration_sha256,
        model_configuration: *configuration.model_configuration(),
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        workload_configuration: configuration.workload_configuration().copied(),
        execution_configuration: configuration.execution_configuration().clone(),
        device: device.clone(),
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        runtime_route,
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        forward_state: None,
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        prediction_parameters: None,
        #[cfg(any(feature = "cpu", feature = "rocm"))]
        completion: completion::BurnCompletionSlot::default(),
    })
}

fn copy_text(value: &str) -> Result<String, BurnParameterInitializationError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnParameterInitializationError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
