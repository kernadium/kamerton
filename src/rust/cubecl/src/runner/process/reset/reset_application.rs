//! Executable `reset-neurons` on the offered HIP route: one explicit reset action over the authenticated
//! current state (PROTOCOL-001 `phase_payload_bindings.reset-neurons` and
//! `reset_neurons_request_mapping`; OPT-AGE-001 `neuron_reset_transaction`).
//!
//! The selection leaf is parsed first. The state join follows: the descriptor's generation is
//! adopted and the parameters are captured under it with their fingerprint recomputed; a later
//! state is authority only through its `parameter_state_report`, the initial state only through
//! its record; and `last_reset_event` is bound exactly while the ledger has entries. The runner
//! mints the post-reset generation; rust_cubecl's production provider draws the PRNG-001
//! material; one engine transaction reinitializes the selected cohorts, zeroes their moments,
//! re-encodes q8 blocks, resets both beta products and advances the ledger without an update.
//! The event's action identity is the request_sha256 and its policy is null. The four next-state
//! members and the event publish with the report last.
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::EngineRequest;

use crate::optimizer::OptimizerResetCoordinate;
use crate::{
    CubeClParameterGenerationId, CubeClResetMaterialProvider, capture_training_parameters,
};

use super::apply_inputs::{self, Input};
use super::capability_admission::{self, CapabilityRequirement};
use super::initial_state::{self, ConsumedState};
use super::optimizer_transaction::{self, NextState, SourceState};
use super::phase_authority::{self, ResetTransaction};
use super::runtime_adapter;
use super::{
    apply_failure, last_reset_event,
    operation_failure::OperationFailure,
    reset_request, state_report, update_evidence,
    verb_publication::{PreparedOutcome, StateVerb, VerbContext},
};

/// Every reset input after authentication and the report join.
struct ResetInputs<'a> {
    parameters: Input<'a>,
    state: SourceState<'a>,
    record: Input<'a>,
    initialization: InitializationRecord,
    coordinates: Vec<OptimizerResetCoordinate>,
    generation: String,
    reported: bool,
}

/// Prepares one admitted reset-neurons request on its resolved runtime route, recording the source
/// state configuration it admits in `verb`; the dispatcher publishes the outcome.
pub(super) fn prepare(verb: &mut StateVerb<'_>) -> PreparedOutcome {
    let context = verb.context;
    let VerbContext {
        request,
        runtime_route,
        ..
    } = context;
    let configuration = reset_request::admit(request).map_err(OperationFailure::usage)?;
    let input =
        |role: &str| apply_inputs::authenticated_input(request, context.authenticated, role);
    let coordinates = reset_request::selection(input("reset_selection")?.bytes, &configuration)
        .map_err(OperationFailure::usage)?;
    runtime_adapter::require_compiled_route(runtime_route)?;
    let execution = request.requested_execution();
    for dtype in [execution.storage_dtype(), execution.master_dtype()] {
        capability_admission::admit(runtime_route, CapabilityRequirement::Storage(dtype))?;
    }
    let state = SourceState {
        descriptor: input("optimizer_state")?,
        tensorpack: input("optimizer_state_tensorpack")?,
        ledger: input("neuron_reset_ledger")?,
    };
    let generation =
        update_evidence::descriptor_member(state.descriptor.bytes, "parameter_generation_id")?;
    let reported = state_report::join(request, context.authenticated, &generation)?;
    let record = input("initialization_record")?;
    let parameters = input("parameters")?;
    let initialization = apply_inputs::admit_record(record, &configuration)?;
    let inputs = ResetInputs {
        parameters,
        state,
        initialization,
        record,
        coordinates,
        generation,
        reported,
    };
    let (next, event) =
        capability_admission::run_state_verb(runtime_route, configuration, &inputs, verb)?;
    publish_reset(request, inputs.state, next, event)
}

fn publish_reset(
    request: &EngineRequest,
    state: SourceState<'_>,
    next: NextState,
    event: (Vec<u8>, String),
) -> PreparedOutcome {
    let published =
        optimizer_transaction::reset_publication(request, state, next, (event.0, &event.1))?;
    Ok((
        published.members,
        update_evidence::provenance(
            Vec::new(),
            published.evidence,
            &published.source_configuration,
        ),
    ))
}

impl capability_admission::StateRun for ResetInputs<'_> {
    type Product = (NextState, (Vec<u8>, String));

    /// Joins the complete state, then runs the one reset transaction and dumps the next state with
    /// the produced event bytes and its post-reset ledger digest.
    fn run(
        &self,
        device: &cubecl::Device,
        configuration: AdmittedConfiguration,
        verb: &mut StateVerb<'_>,
    ) -> Result<Self::Product, OperationFailure> {
        let inputs = self;
        let context = verb.context;
        let generation = CubeClParameterGenerationId::parse(&inputs.generation)
            .ok_or_else(|| OperationFailure::io("descriptor generation is not a SHA-256"))?;
        let engine = capture_training_parameters(
            device,
            &configuration,
            inputs.parameters.artifact(),
            generation,
        )?;
        let fingerprint = optimizer_transaction::source_fingerprint(&engine)?
            .as_str()
            .to_owned();
        if !inputs.reported && fingerprint != inputs.generation {
            return Err(OperationFailure::usage(
                "a later training state requires its parameter_state_report producer report",
            ));
        }
        let post = phase_authority::post_reset_generation(&transaction(
            &configuration,
            inputs,
            &fingerprint,
            &coordinate_pairs(&inputs.coordinates),
        ))?;
        let mut training = optimizer_transaction::load_training(
            configuration,
            inputs.initialization.clone(),
            engine,
            inputs.state,
        )?;
        if !inputs.reported {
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
            last_reset_event::supplied(context.request, context.authenticated)?,
            &training,
            inputs.state.ledger.reference,
        )?;
        verb.admitted_source_configuration =
            Some(optimizer_transaction::source_configuration(&training)?);
        let candidate = training
            .prepare_optimizer_reset(
                &inputs.coordinates,
                (context.request_sha256, None),
                &CubeClResetMaterialProvider::new(
                    training.configuration(),
                    training.initialization_record(),
                    &inputs.generation,
                ),
                &post,
            )
            .map_err(apply_failure::adoption)?;
        training
            .adopt_optimizer_reset(candidate)
            .map_err(apply_failure::adoption)?;
        let publication = training
            .last_reset_publication()
            .ok_or_else(|| OperationFailure::failed("the reset published no event"))?;
        let event = (
            publication.event_payload().to_vec(),
            publication.generation_ledger_sha256().to_owned(),
        );
        Ok((optimizer_transaction::dump_next(&training, post)?, event))
    }
}

fn coordinate_pairs(coordinates: &[OptimizerResetCoordinate]) -> Vec<(u64, u64)> {
    coordinates
        .iter()
        .map(|coordinate| (coordinate.block_number(), coordinate.intermediate_index()))
        .collect()
}

fn transaction<'a>(
    configuration: &'a AdmittedConfiguration,
    inputs: &'a ResetInputs<'a>,
    fingerprint: &'a str,
    coordinates: &'a [(u64, u64)],
) -> ResetTransaction<'a> {
    ResetTransaction {
        configuration_sha256: configuration.configuration_sha256(),
        source_generation: &inputs.generation,
        source_fingerprint: fingerprint,
        source_state: [
            inputs.state.descriptor.bytes,
            inputs.state.tensorpack.bytes,
            inputs.state.ledger.bytes,
        ],
        initialization_record: inputs.record.bytes,
        coordinates,
    }
}
