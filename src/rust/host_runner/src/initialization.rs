//! Shared ordinary host initialization composition over configuration, parameter, and state ports.
//!
//! Ordinary initialization consumes only explicit authenticated seed input and emits an ordinary
//! lineage record. Generator-owned case manifests and events are not request authorities.

use super::parameter_adapters::RegistryParameterSource;
use core::fmt;

use kamerton_contracts::v1::{
    ArtifactReference, OutputDeclaration, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;

use crate::configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, InitializationRecord,
    ParameterShapePlan,
};
use crate::random_number_generation::RandomInputError;
use kamerton_host_optimizer::{
    NeuronResetGenerationLedger, OptimizerStateAndLedger, OptimizerStateBindings,
    OptimizerStateCodecError, OptimizerStateError, create_state,
    dump_state as dump_optimizer_state,
};
use kamerton_host_parameters::{
    ParameterInitializationError, dump_parameter_state, initialize_parameters,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Exact native construction failure class; caller owns protocol/capability publication.
pub enum InitializationFailureClass {
    /// Authenticated input was outside the initialization grammar.
    Input,
    /// Configuration or output authority was inconsistent.
    Authority,
    /// Construction failed after admission.
    Failed,
    /// A nonfinite native value was observed.
    NonFinite,
    /// The frozen strict canonical initialization math provider was unavailable.
    CapabilityRefused,
}

#[derive(Debug)]
/// Typed initialization construction refusal without partial output adoption.
pub struct InitializationFailure {
    class: InitializationFailureClass,
    message: Box<str>,
}

impl InitializationFailure {
    /// Classifies an initialization-input admission refusal.
    pub fn input(error: crate::configuration::ConfigurationError) -> Self {
        failure(InitializationFailureClass::Input, error.to_string())
    }

    /// Returns the exact construction failure class.
    #[must_use]
    pub const fn class(&self) -> InitializationFailureClass {
        self.class
    }

    /// Returns the retained explanation.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for InitializationFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for InitializationFailure {}

/// Complete ordinary initialization outputs, prepared before create-once publication.
pub struct InitializationProduct {
    /// Exact ordinary lineage bytes.
    pub initialization_record: Vec<u8>,
    /// Complete binary32 master TensorPack bytes.
    pub initial_parameters: Vec<u8>,
    /// Complete optimizer members, iff configuration admits optimizer state.
    pub training: Option<InitializationTrainingProduct>,
}

/// Complete initial optimizer members bound to the ordinary initialization record.
pub struct InitializationTrainingProduct {
    /// Exact fresh state TensorPack bytes.
    pub initial_optimizer_state_tensorpack: Vec<u8>,
    /// Exact root neuron reset ledger bytes.
    pub initial_neuron_reset_ledger: Vec<u8>,
    /// Complete state descriptor bytes.
    pub initial_optimizer_state: Vec<u8>,
}

/// Constructs shared ordinary host artifacts without admitting an engine execution route.
///
/// Callers retain exact requested/resolved execution checks and create-once publication.
///
/// # Errors
/// Refuses configuration, initialization, output, numeric, state, or serialization failures.
pub fn prepare(
    configuration: &ProtocolJsonValue,
    initialization_input: &AuthenticatedInitializationInput,
    outputs: &[OutputDeclaration],
) -> Result<InitializationProduct, InitializationFailure> {
    let admitted = admit_configuration(configuration)?;
    let parameters = initialize_parameters(
        admitted.model_configuration(),
        initialization_input.parameter_seed(),
    )
    .map_err(map_parameter_initialization_error)?;
    let engine_dump = dump_parameter_state(admitted.model_configuration(), &parameters)
        .map_err(|error| failure(InitializationFailureClass::Failed, error.to_string()))?;
    let (initial_parameters, artifact) = engine_dump.into_parts();
    let parameter_reference = output_reference(outputs, "initial_parameters", &initial_parameters)?;
    let parameter_plan = ParameterShapePlan::new(admitted.model_configuration());
    let source = RegistryParameterSource::new(&parameters);
    let Some(optimizer) = admitted.optimizer_configuration() else {
        let record = InitializationRecord::create(
            admitted.model_configuration(),
            initialization_input,
            parameter_reference,
            artifact.parameter_generation_id().as_str(),
            None,
        )
        .and_then(|record| record.serialize())
        .map_err(|error| failure(InitializationFailureClass::Failed, error.to_string()))?;
        return Ok(InitializationProduct {
            initialization_record: record,
            initial_parameters,
            training: None,
        });
    };
    let state =
        create_state(optimizer, &parameter_plan, &source).map_err(map_optimizer_state_error)?;
    let bindings = OptimizerStateBindings::new(&parameter_plan, &admitted, &source)
        .map_err(map_optimizer_codec_error)?;
    let state_bytes = kamerton_host_optimizer::dump_state_tensorpack(&bindings, &state)
        .map_err(map_optimizer_codec_error)?;
    let state_reference =
        output_reference(outputs, "initial_optimizer_state_tensorpack", &state_bytes)?;
    let record = InitializationRecord::create(
        admitted.model_configuration(),
        initialization_input,
        parameter_reference,
        artifact.parameter_generation_id().as_str(),
        Some(state_reference),
    )
    .map_err(|error| failure(InitializationFailureClass::Failed, error.to_string()))?;
    let record_bytes = record
        .serialize()
        .map_err(|error| failure(InitializationFailureClass::Failed, error.to_string()))?;
    let ledger = NeuronResetGenerationLedger::root(&sha256_hex(&record_bytes))
        .map_err(|error| failure(InitializationFailureClass::Failed, error.to_string()))?;
    let payloads = dump_optimizer_state(
        &bindings,
        &OptimizerStateAndLedger::new(state, ledger),
        &record,
    )
    .map_err(map_optimizer_codec_error)?;
    let (initial_optimizer_state, initial_optimizer_state_tensorpack, initial_neuron_reset_ledger) =
        payloads.into_parts();
    if state_bytes != initial_optimizer_state_tensorpack {
        return Err(failure(
            InitializationFailureClass::Failed,
            "initial state TensorPack changed during lineage publication",
        ));
    }
    Ok(InitializationProduct {
        initialization_record: record_bytes,
        initial_parameters,
        training: Some(InitializationTrainingProduct {
            initial_optimizer_state_tensorpack,
            initial_neuron_reset_ledger,
            initial_optimizer_state,
        }),
    })
}

fn admit_configuration(
    configuration: &ProtocolJsonValue,
) -> Result<AdmittedConfiguration, InitializationFailure> {
    let bytes = canonicalize_protocol_json(configuration).map_err(|_| {
        failure(
            InitializationFailureClass::Authority,
            "configuration is not canonical",
        )
    })?;
    let admitted = AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))
        .map_err(|error| failure(InitializationFailureClass::Authority, error.to_string()))?;
    if admitted.workload_configuration().is_some() {
        return Err(failure(
            InitializationFailureClass::Authority,
            "init has no workload",
        ));
    }
    Ok(admitted)
}

/// Binds one declared output role to its exact serialized bytes.
///
/// # Errors
/// Refuses when the named output role is absent from the request declarations.
pub fn output_reference(
    outputs: &[OutputDeclaration],
    name: &str,
    bytes: &[u8],
) -> Result<ArtifactReference, InitializationFailure> {
    let output = outputs
        .iter()
        .find(|output| output.name() == name)
        .ok_or_else(|| {
            failure(
                InitializationFailureClass::Authority,
                "initialization output role is absent",
            )
        })?;
    Ok(ArtifactReference::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    ))
}

fn map_parameter_initialization_error(
    error: ParameterInitializationError,
) -> InitializationFailure {
    let class = match error {
        ParameterInitializationError::NonFiniteValue => InitializationFailureClass::NonFinite,
        ParameterInitializationError::Random(
            RandomInputError::StrictScalarSemanticsUnsupported,
        ) => InitializationFailureClass::CapabilityRefused,
        _ => InitializationFailureClass::Failed,
    };
    failure(class, format!("parameter initialization failed: {error}"))
}

fn map_optimizer_state_error(error: OptimizerStateError) -> InitializationFailure {
    let class = if matches!(error, OptimizerStateError::NonFiniteParameterValue) {
        InitializationFailureClass::NonFinite
    } else {
        InitializationFailureClass::Failed
    };
    failure(class, format!("optimizer initialization failed: {error}"))
}

fn map_optimizer_codec_error(error: OptimizerStateCodecError) -> InitializationFailure {
    let class = if matches!(
        error,
        OptimizerStateCodecError::NonFiniteStateValue
            | OptimizerStateCodecError::State(OptimizerStateError::NonFiniteParameterValue)
    ) {
        InitializationFailureClass::NonFinite
    } else {
        InitializationFailureClass::Failed
    };
    failure(class, format!("optimizer-state projection failed: {error}"))
}

fn failure(
    class: InitializationFailureClass,
    message: impl Into<Box<str>>,
) -> InitializationFailure {
    InitializationFailure {
        class,
        message: message.into(),
    }
}
