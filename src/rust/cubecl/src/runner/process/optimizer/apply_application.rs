//! Executable `apply-optimizer`: one authenticated optimizer update, published as one transaction.
//!
//! The source state is authenticated and joined before numerical work: the gradient snapshot's
//! producer-bound generation must be the descriptor's, the recomputed fingerprint must be the
//! snapshot's, and the initialization record must root the ledger; `last_reset_event` is required
//! and bound exactly while the ledger has entries. The runner's phase authority
//! mints the next generation; one native step computes the private candidate; the four next-state
//! artifacts and the update evidence are published only after every result validates. No forward,
//! backward or replacement gradient runs.
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;

use crate::optimizer::OptimizerFreezeSelection;
use crate::{CubeClParameterGenerationId, adopt_gradient_snapshot, capture_training_parameters};

use super::apply_inputs::{self, ApplyInputs};
use super::capability_admission::{self, CapabilityRequirement};
use super::initial_state::{self, ConsumedState};
use super::optimizer_transaction::{self, Before, NextState};
use super::phase_authority::{self, TransactionIdentity};
use super::runtime_adapter;
use super::update_evidence;
use super::{
    apply_failure, apply_request, last_reset_event,
    operation_failure::OperationFailure,
    verb_publication::{PreparedOutcome, StateVerb, VerbContext},
};

/// Prepares one admitted apply-optimizer request on its resolved runtime route, recording the
/// source state configuration it admits in `verb`; the dispatcher publishes the outcome.
pub(super) fn prepare(verb: &mut StateVerb<'_>) -> PreparedOutcome {
    let VerbContext {
        request,
        authenticated,
        runtime_route,
        ..
    } = verb.context;
    let configuration = apply_request::admit(request).map_err(OperationFailure::usage)?;
    let inputs = apply_inputs::admit(request, authenticated, &configuration)?;
    let master = request.requested_execution().master_dtype();
    capability_admission::admit(runtime_route, CapabilityRequirement::Storage(master))?;
    let product = runtime_adapter::run_on_route(runtime_route, "apply-optimizer", |device| {
        run(device, configuration, &inputs, verb)
    })?;
    publication(request, &inputs, product)
}

fn run(
    device: &cubecl::Device,
    configuration: AdmittedConfiguration,
    inputs: &ApplyInputs<'_>,
    verb: &mut StateVerb<'_>,
) -> Result<NextState, OperationFailure> {
    let evidence = &inputs.evidence;
    let generation = CubeClParameterGenerationId::parse(&evidence.parameter_generation_id)
        .ok_or_else(|| OperationFailure::io("snapshot generation is not a SHA-256"))?;
    let next_generation = phase_authority::next_generation(&transaction(&configuration, inputs))?;
    let engine = capture_training_parameters(
        device,
        &configuration,
        inputs.parameters.artifact(),
        generation,
    )?;
    if optimizer_transaction::source_fingerprint(&engine)?.as_str()
        != evidence.parameter_fingerprint_sha256.as_ref()
    {
        return Err(OperationFailure::usage(
            "the gradient snapshot fingerprints other parameter content",
        ));
    }
    let freeze =
        OptimizerFreezeSelection::new(configuration.model_configuration(), &inputs.frozen_ordinals)
            .map_err(apply_failure::step)?;
    let mut training = optimizer_transaction::load_training(
        configuration,
        inputs.initialization.clone(),
        engine,
        inputs.state,
    )?;
    // A graph-only generation (the fingerprint) is authority only for the initial state; a
    // producer-adopted generation was authorized when the gradients were produced.
    let engine = training.engine();
    if Some(engine.parameter_generation_id()) == engine.parameter_fingerprint() {
        initial_state::require_initial_state(
            &training,
            &ConsumedState {
                parameters: inputs.parameters.reference,
                state_tensorpack: inputs.state.tensorpack.reference,
                state_bytes: inputs.state.tensorpack.bytes,
            },
        )?;
    }
    last_reset_event::require_bound(
        inputs.last_reset_event,
        &training,
        inputs.state.ledger.reference,
    )?;
    verb.admitted_source_configuration =
        Some(optimizer_transaction::source_configuration(&training)?);
    let gradients = adopt_gradient_snapshot(training.engine(), inputs.snapshot.artifact())?;
    optimizer_transaction::update(&mut training, &gradients, &freeze, next_generation)
}

fn transaction<'a>(
    configuration: &'a AdmittedConfiguration,
    inputs: &'a ApplyInputs<'a>,
) -> TransactionIdentity<'a> {
    let evidence = &inputs.evidence;
    TransactionIdentity {
        configuration_sha256: configuration.configuration_sha256(),
        source_generation: &evidence.parameter_generation_id,
        input: (&evidence.input.byte_count, &evidence.input.sha256),
        target: (&evidence.target.byte_count, &evidence.target.sha256),
        frozen_ordinals: &inputs.frozen_ordinals,
    }
}

fn publication(
    request: &EngineRequest,
    inputs: &ApplyInputs<'_>,
    next: NextState,
) -> PreparedOutcome {
    let published = optimizer_transaction::publication(
        request,
        &Before {
            parameters: inputs.parameters.reference,
            source: inputs.state,
            generation: &inputs.evidence.parameter_generation_id,
            freeze: inputs.freeze.reference,
            updates: 1,
        },
        next,
    )?;
    Ok((
        published.members,
        update_evidence::provenance(
            Vec::new(),
            published.evidence,
            &published.source_configuration,
        ),
    ))
}
