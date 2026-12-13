//! rust_cubecl initialization composition over the native engine and optimizer owners.
//!
//! Ordinary initialization consumes only the admitted configuration and the authenticated seed
//! input. The initial generation is the engine's authenticated fingerprint of the published
//! parameters (PROTOCOL-001 parameter_generation_authority.initialization); the runner binds it,
//! the parameter reference, and any optimizer-state reference into the ordinary lineage record,
//! then roots the reset ledger at that record's digest.

use core::fmt;
use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, InitializationRecord,
    OptimizerConfiguration,
};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, OutputDeclaration};
use kamerton_cryptography::sha256_hex;
pub(super) use kamerton_host_runner::initialization::InitializationProduct;
use kamerton_host_runner::initialization::InitializationTrainingProduct;

use crate::CubeClOptimizerAllocationPort;
use crate::engine::{
    CubeClParameterInitializationError, InitializedCubeClEngine, dump_state, initialize,
};
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, create_state, dump_state as dump_optimizer_state,
    dump_state_tensorpack,
};

use super::request_semantics;

/// Outcome class of one refused initialization, mapped to the shared exit taxonomy by the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InitializationFailureClass {
    /// The authenticated seed input is not the closed canonical seed record.
    Input,
    /// The admitted configuration contradicts the init authority.
    Authority,
    /// Execution failed after admission.
    Failed,
    /// A nonfinite initial value was observed on the admitted route.
    NonFinite,
    /// The reached runtime route has no rust_cubecl implementation in this executable.
    NotImplemented,
}

/// One typed initialization refusal with its protocol-facing message.
#[derive(Debug)]
pub(super) struct InitializationFailure {
    class: InitializationFailureClass,
    message: Box<str>,
}

impl InitializationFailure {
    pub(super) fn input(error: &kamerton_configuration::ConfigurationError) -> Self {
        failure(InitializationFailureClass::Input, error.to_string())
    }

    pub(super) const fn class(&self) -> InitializationFailureClass {
        self.class
    }

    pub(super) fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for InitializationFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for InitializationFailure {}

/// Initializes, checkpoints, and records one parameter generation on `device`.
pub(super) fn prepare(
    device: &cubecl::Device,
    request: &EngineRequest,
    initialization_input: &AuthenticatedInitializationInput,
) -> Result<InitializationProduct, InitializationFailure> {
    let configuration = request_semantics::admit_configuration(request)
        .map_err(|message| failure(InitializationFailureClass::Authority, message))?;
    let engine = initialize(device, &configuration, initialization_input)
        .map_err(map_parameter_initialization_error)?;
    let (initial_parameters, artifact) = dump_state(&engine)
        .map_err(|error| failed("parameter checkpoint", &error))?
        .into_parts();
    let lineage = Lineage {
        configuration: &configuration,
        initialization_input,
        parameter_reference: output_reference(
            request.expected_outputs(),
            "initial_parameters",
            &initial_parameters,
        )?,
        parameter_generation_id: artifact.parameter_generation_id().as_str(),
    };
    let Some(optimizer) = configuration.optimizer_configuration() else {
        return Ok(InitializationProduct {
            initialization_record: lineage.record_bytes(None)?,
            initial_parameters,
            training: None,
        });
    };
    let (initialization_record, training) =
        training_lineage(&engine, &lineage, optimizer, request.expected_outputs())?;
    Ok(InitializationProduct {
        initial_parameters,
        initialization_record,
        training: Some(training),
    })
}

/// Everything the ordinary lineage record binds, captured once.
struct Lineage<'a> {
    configuration: &'a AdmittedConfiguration,
    initialization_input: &'a AuthenticatedInitializationInput,
    parameter_reference: ArtifactReference,
    parameter_generation_id: &'a str,
}

impl Lineage<'_> {
    fn record_bytes(
        &self,
        state_reference: Option<ArtifactReference>,
    ) -> Result<Vec<u8>, InitializationFailure> {
        InitializationRecord::create(
            self.configuration.model_configuration(),
            self.initialization_input,
            self.parameter_reference.clone(),
            self.parameter_generation_id,
            state_reference,
        )
        .and_then(|record| record.serialize())
        .map_err(|error| failed("initialization record", &error))
    }
}

/// Creates fresh resident optimizer state and publishes its lineage rooted at the record.
///
/// The state TensorPack is projected first because the record references it; the complete dump
/// under the rooted ledger must then reproduce those exact bytes.
fn training_lineage(
    engine: &InitializedCubeClEngine,
    lineage: &Lineage<'_>,
    optimizer: &OptimizerConfiguration,
    outputs: &[OutputDeclaration],
) -> Result<(Vec<u8>, InitializationTrainingProduct), InitializationFailure> {
    let port = CubeClOptimizerAllocationPort::new(engine);
    let registry = engine.parameter_registry();
    let state = create_state(
        optimizer,
        lineage.configuration.model_configuration(),
        registry,
        &port,
    )
    .map_err(|error| failed("optimizer-state creation", &error))?;
    let state_tensorpack = dump_state_tensorpack(lineage.configuration, registry, &state, &port)
        .map_err(|error| failed("optimizer-state checkpoint", &error))?;
    let state_reference = output_reference(
        outputs,
        "initial_optimizer_state_tensorpack",
        &state_tensorpack,
    )?;
    let record = lineage.record_bytes(Some(state_reference))?;
    let ledger = OptimizerNeuronResetGenerationLedger::root(&sha256_hex(&record))
        .map_err(|error| failed("neuron reset ledger root", &error))?;
    let (descriptor, tensorpack, ledger_bytes, _, _) =
        dump_optimizer_state(lineage.configuration, registry, &state, &ledger, &port)
            .map_err(|error| failed("optimizer-state lineage", &error))?
            .into_parts();
    if tensorpack != state_tensorpack {
        return Err(failure(
            InitializationFailureClass::Failed,
            "initial state TensorPack changed during lineage publication",
        ));
    }
    Ok((
        record,
        InitializationTrainingProduct {
            initial_optimizer_state_tensorpack: tensorpack,
            initial_neuron_reset_ledger: ledger_bytes,
            initial_optimizer_state: descriptor,
        },
    ))
}

/// Binds exact output bytes to the request's declared role, contract, media type, and path.
pub(super) fn output_reference(
    outputs: &[OutputDeclaration],
    name: &str,
    bytes: &[u8],
) -> Result<ArtifactReference, InitializationFailure> {
    kamerton_host_runner::initialization::output_reference(outputs, name, bytes)
        .map_err(|error| failure(InitializationFailureClass::Authority, error.message()))
}

fn map_parameter_initialization_error(
    error: CubeClParameterInitializationError,
) -> InitializationFailure {
    let class = match error {
        CubeClParameterInitializationError::NonFiniteValue => InitializationFailureClass::NonFinite,
        CubeClParameterInitializationError::Configuration(_) => {
            InitializationFailureClass::Authority
        }
        // The runner refuses under the registered strict scalar predicate before init runs;
        // a battery failure after a passing admission in the same process is a failed outcome.
        _ => InitializationFailureClass::Failed,
    };
    failure(class, format!("parameter initialization failed: {error}"))
}

fn failed(stage: &str, error: &dyn fmt::Display) -> InitializationFailure {
    failure(
        InitializationFailureClass::Failed,
        format!("{stage} failed: {error}"),
    )
}

pub(super) fn failure(
    class: InitializationFailureClass,
    message: impl Into<Box<str>>,
) -> InitializationFailure {
    InitializationFailure {
        class,
        message: message.into(),
    }
}
