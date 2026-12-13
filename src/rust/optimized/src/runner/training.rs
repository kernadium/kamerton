//! Complete ordinary host-state joins, resident train, and explicit reset publication.

pub(super) mod resident_sequence;

use super::ResetAction;
use super::{
    publication::{Members, Product, provenance},
    snapshots::{self, Phase},
    state, tensors,
};
use crate::engine::Engine;
use kamerton_configuration::ParameterShapePlan;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue, snapshot_json::string};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    ordinary_session::PreparedSession,
    request_roles::{apply_request, reset_request, train_step_request},
    training_state::{bytes, reference},
};
use kamerton_runner_support::{AuthenticatedInputs, RunnerInvocation};
use kamerton_tensorpack::encode_tensorpack;

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    request_sha256: &str,
) -> Result<Product, OperationFailure> {
    match request.verb() {
        "train-step" => step(Some(invocation), request, inputs),
        "train" => sequence(request, inputs),
        "apply-optimizer" => apply(request, inputs),
        "reset-neurons" => reset(request, inputs, request_sha256),
        _ => Err(OperationFailure::usage(
            "nontraining operation reached training owner",
        )),
    }
}

pub(super) struct StateIdentity {
    generation: String,
    update_count: u64,
}

fn identity(state: &state::TrainingState) -> StateIdentity {
    StateIdentity {
        generation: state
            .engine
            .parameters()
            .registry()
            .generation_id()
            .to_owned(),
        update_count: state
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .update_count(),
    }
}

pub(super) fn freeze(
    inputs: &AuthenticatedInputs,
    engine: &Engine,
) -> Result<kamerton_host_optimizer::OptimizerFreezeSelection, OperationFailure> {
    kamerton_host_runner::training_freeze::admit(
        bytes(inputs, "freeze_selection")?,
        &ParameterShapePlan::new(&engine.model()),
    )
}

pub(super) fn final_members(state: &state::TrainingState) -> Result<Members, OperationFailure> {
    let parameters = state.engine.parameters().dump()?.into_parts().0;
    let (descriptor, tensorpack, ledger) = state
        .engine
        .dump_optimizer(&state.optimizer, &state.initialization)?
        .into_parts();
    Ok(vec![
        ("next_parameters", parameters),
        ("next_optimizer_state", descriptor),
        ("next_optimizer_state_tensorpack", tensorpack),
        ("next_neuron_reset_ledger", ledger),
    ])
}

fn step(
    invocation: Option<&RunnerInvocation>,
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let admission = train_step_request::admit(request).map_err(OperationFailure::usage)?;
    if admission.unactivated_variant {
        return Err(OperationFailure::unimplemented(
            "training diagnostic variant is not activated",
        ));
    }
    let input = tensors::input(request, inputs, &admission.configuration, "input")?;
    let target = tensors::target(request, inputs, &admission.configuration, "target")?;
    let batch = tensors::workload_batch(&admission.configuration)?;
    let mut state = state::training(request, inputs, admission.configuration)?;
    let freeze = freeze(inputs, &state.engine)?;
    let before = identity(&state);
    let fingerprint = state
        .engine
        .parameters()
        .verified_fingerprint_sha256()?
        .to_owned();
    state
        .engine
        .forward(input, batch, reference(request, "input")?.sha256())?;
    let output = state
        .engine
        .forward_state()
        .ok_or_else(|| OperationFailure::failed("forward state absent"))?
        .output()
        .record("output")?;
    let result = state
        .engine
        .backward(target.target(), reference(request, "input")?.sha256())?;
    let mut members = vec![
        (
            "output",
            encode_tensorpack(vec![output]).map_err(OperationFailure::failed)?,
        ),
        ("backward_output", tensors::backward(&result)?),
        ("gradient_snapshot", result.gradients().dump()?),
    ];
    state.engine.apply_optimizer(
        &mut state.optimizer,
        result.gradients(),
        &freeze,
        &state.initialization,
    )?;
    members.extend(final_members(&state)?);
    let mut evidence = if let Some(invocation) = invocation {
        snapshots::attach(
            invocation,
            request,
            &state.engine,
            &members,
            Phase {
                generation: &before.generation,
                fingerprint: &fingerprint,
                input: reference(request, "input")?,
                target: Some(reference(request, "target")?),
            },
            false,
        )?
    } else {
        provenance()
    };
    add_update(request, &state, &before, &members, &mut evidence)?;
    Ok(Product::ordinary(members, evidence))
}

fn sequence(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let mut prepared = resident_sequence::PreparedTrain::new(request, inputs)?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

fn apply(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    let configuration = apply_request::admit(request).map_err(OperationFailure::usage)?;
    let mut state = state::training(request, inputs, configuration)?;
    let authority = super::retained::gradient_authority(request, inputs, &state.engine)?;
    let gradients = state.engine.capture_gradients(
        bytes(inputs, "gradient_snapshot")?,
        crate::engine::GradientAuthority {
            configuration_sha256: state.engine.configuration().configuration_sha256(),
            generation: &authority.generation,
            fingerprint: &authority.fingerprint,
            payload: reference(request, "gradient_snapshot")?,
            input: &authority.input,
            target: authority
                .target
                .as_ref()
                .ok_or_else(|| OperationFailure::usage("original target absent"))?,
            batch_identity: authority.input.sha256(),
        },
    )?;
    let freeze = freeze(inputs, &state.engine)?;
    let before = identity(&state);
    state.engine.apply_optimizer(
        &mut state.optimizer,
        &gradients,
        &freeze,
        &state.initialization,
    )?;
    let members = final_members(&state)?;
    let mut evidence = provenance();
    add_update(request, &state, &before, &members, &mut evidence)?;
    Ok(Product::ordinary(members, evidence))
}

fn reset(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    request_sha256: &str,
) -> Result<Product, OperationFailure> {
    let configuration = reset_request::admit(request)
        .map_err(OperationFailure::usage)?
        .configuration;
    let coordinates = kamerton_host_runner::reset_selection::admit(
        bytes(inputs, "reset_selection")?,
        configuration.model_configuration(),
    )?;
    let mut state = state::training(request, inputs, configuration)?;
    let result = state.engine.reset_neurons(
        &mut state.optimizer,
        &state.initialization,
        ResetAction {
            coordinates: &coordinates,
            ledger: bytes(inputs, "neuron_reset_ledger")?,
            request_sha256,
        },
    )?;
    let (descriptor, tensorpack, ledger) = result.optimizer.into_parts();
    let members = vec![
        ("next_parameters", result.parameters.into_parts().0),
        ("next_optimizer_state", descriptor),
        ("next_optimizer_state_tensorpack", tensorpack),
        ("next_neuron_reset_ledger", ledger),
        ("neuron_reset_event", result.event),
    ];
    let mut evidence = provenance();
    snapshots::set(
        &mut evidence,
        "source_state_configuration_sha256",
        string(&state.source_configuration),
    )?;
    Ok(Product::ordinary(members, evidence))
}

fn add_update(
    request: &EngineRequest,
    state: &state::TrainingState,
    before: &StateIdentity,
    members: &Members,
    evidence: &mut ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let outputs = snapshots::outputs(request, members)?;
    snapshots::set(
        evidence,
        "update_evidence",
        kamerton_host_runner::update_evidence::update(
            request,
            kamerton_host_runner::update_evidence::StateSide {
                generation: &before.generation,
                update_count: before.update_count,
            },
            kamerton_host_runner::update_evidence::StateSide {
                generation: &identity(state).generation,
                update_count: identity(state).update_count,
            },
            &outputs,
            kamerton_host_runner::producer_report::find,
        )?,
    )?;
    snapshots::set(
        evidence,
        "source_state_configuration_sha256",
        string(&state.source_configuration),
    )
}

/// In-memory training uses the same state owner and arithmetic, without producer publication.
pub(super) fn prepare_memory(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
) -> Result<Product, OperationFailure> {
    match request.verb() {
        "train-step" => step(None, request, inputs),
        "train" => sequence(request, inputs),
        _ => Err(OperationFailure::unimplemented(
            "memory training verb not offered",
        )),
    }
}
