//! Authenticated initial or producer-bound training-state resume with unchanged saved generations.

use super::operation_error::OperationFailure;
use crate::configuration::{
    AdmittedConfiguration, ConfigurationError, InitializationRecord, ParameterShapePlan,
};
use crate::parameter_adapters::RegistryParameterSource;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};
use kamerton_host_optimizer as optimizer;
use kamerton_host_parameters as engine;
use kamerton_runner_support::AuthenticatedInputs;

/// Complete authenticated host components; graph/runtime construction stays engine-owned.
pub struct TrainingState {
    /// Immutable canonical master registry with the original transaction generation.
    pub parameters: engine::ParameterRegistry,
    /// Authenticated optimizer state and reset lineage.
    pub optimizer: optimizer::OptimizerStateAndLedger,
    /// Exact original ordinary initialization record.
    pub initialization: InitializationRecord,
}

impl TrainingState {
    /// Borrows the exact source descriptor configuration identity, not the destination identity.
    pub fn source_configuration(&self) -> Result<&str, OperationFailure> {
        self.optimizer
            .optimizer_state()
            .source_state_configuration_sha256()
            .ok_or_else(|| OperationFailure::usage("source descriptor configuration absent"))
    }
}

/// Authenticates initial or producer-bound state without constructing any graph/runtime owner.
pub fn load(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<TrainingState, OperationFailure> {
    let initialization = initialization(request, authenticated, configuration)?;
    let parameters = reference(request, "parameters")?;
    let engine = super::parameter_state::capture(request, authenticated, configuration)?;
    let initial = !request
        .inputs()
        .iter()
        .any(|value| value.name() == "parameter_state_report");
    if initial {
        require_same_content(parameters, initialization.parameter_tensorpack())?;
        require_same_content(
            reference(request, "optimizer_state_tensorpack")?,
            initialization
                .initial_state_tensorpack()
                .ok_or_else(|| OperationFailure::usage("initialization is graph-only"))?,
        )?;
        if engine.generation_id() != initialization.parameter_generation_id() {
            return Err(OperationFailure::usage(
                "initial generation and parameter fingerprint differ",
            ));
        }
    }
    let optimizer = load_optimizer(
        request,
        authenticated,
        configuration,
        &engine,
        &initialization,
    )?;
    let state = TrainingState {
        parameters: engine,
        optimizer,
        initialization,
    };
    if initial
        && (state
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .update_count()
            != 0
            || !state
                .optimizer
                .neuron_reset_generation_ledger()
                .entries()
                .is_empty())
    {
        return Err(OperationFailure::usage(
            "later training state requires its authenticated producer report",
        ));
    }
    Ok(state)
}

/// Authenticates all optimizer members and reset history against the borrowed current masters.
pub fn load_optimizer(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    engine: &engine::ParameterRegistry,
    initialization: &InitializationRecord,
) -> Result<optimizer::OptimizerStateAndLedger, OperationFailure> {
    let payloads = optimizer::OptimizerStateArtifactPayloads::capture(
        bytes(authenticated, "optimizer_state")?,
        bytes(authenticated, "optimizer_state_tensorpack")?,
        bytes(authenticated, "neuron_reset_ledger")?,
    )?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(engine);
    let bindings = optimizer::OptimizerStateBindings::new(&plan, configuration, &source)?;
    let descriptor = reference(request, "optimizer_state")?;
    let optimizer = optimizer::load_state(
        &bindings,
        &payloads,
        extent(descriptor)?,
        descriptor.sha256(),
        initialization,
    )?;
    super::request_reset_history::authenticate(
        request,
        authenticated,
        configuration,
        &optimizer,
        initialization,
    )?;
    Ok(optimizer)
}

/// Authenticates the exact original ordinary initialization JSON and model binding.
pub fn initialization(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<InitializationRecord, OperationFailure> {
    let record = reference(request, "initialization_record")?;
    let bytes = bytes(authenticated, "initialization_record")?;
    let value = kamerton_contracts::v1::parse_json(bytes).map_err(OperationFailure::io)?;
    if kamerton_contracts::v1::canonicalize_protocol_json(&value).map_err(OperationFailure::io)?
        != bytes
    {
        return Err(OperationFailure::io(
            "initialization record is not canonical JSON",
        ));
    }
    InitializationRecord::admit(
        bytes,
        extent(record)?,
        record.sha256(),
        configuration.model_configuration(),
    )
    .map_err(|error| match error {
        ConfigurationError::Semantic(_) => OperationFailure::usage(error),
        _ => OperationFailure::io(error),
    })
}

/// Borrows a required explicitly declared input role.
pub fn reference<'request>(
    request: &'request EngineRequest,
    role: &str,
) -> Result<&'request ArtifactReference, OperationFailure> {
    request
        .inputs()
        .iter()
        .find(|artifact| artifact.name() == role)
        .ok_or_else(|| OperationFailure::usage("required training input absent"))
}

/// Borrows captured authenticated input bytes for a required role.
pub fn bytes<'input>(
    authenticated: &'input AuthenticatedInputs,
    role: &str,
) -> Result<&'input [u8], OperationFailure> {
    authenticated
        .bytes(role)
        .ok_or_else(|| OperationFailure::io("authenticated training input absent"))
}

/// Parses the exact supplied canonical input extent; envelope authentication precedes this helper.
pub fn extent(artifact: &ArtifactReference) -> Result<u64, OperationFailure> {
    artifact
        .byte_count()
        .parse()
        .map_err(OperationFailure::usage)
}

fn require_same_content(
    actual: &ArtifactReference,
    initial: &ArtifactReference,
) -> Result<(), OperationFailure> {
    if !super::report_value::same_payload(actual, initial) {
        return Err(OperationFailure::usage(
            "current bytes are not authenticated initial state; a producer report is required",
        ));
    }
    Ok(())
}
