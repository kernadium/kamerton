//! Executable train-step over authenticated initial, later or reset training state.
//!
//! One target-free forward, one backward and one update run on the admitted HIP route.
//! Incoming-generation graph artifacts and the next state publish in one create-once transaction.
//! Optional diagnostic capture remains unimplemented; ordinary report and reset-event consumers
//! authenticate the complete state before any source-configuration provenance is retained.
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

use crate::engine::CubeClRuntimeRoute;
use crate::optimizer::OptimizerFreezeSelection;
use crate::{CubeClGraphBackwardResult, CubeClTrainingState};

use super::apply_inputs::{self, Input};
use super::capability_admission::{self, CapabilityRequirement};
use super::gradient_snapshot::{self, GradientSnapshotBinding};
use super::graph_tensors::{self, GraphSources};
use super::optimizer_transaction::{self, Before, NextState, SourceState};
use super::phase_authority::{self, TransactionIdentity};
use super::runtime_adapter;
use super::snapshot_producer::{self, SourceContext};
use super::update_evidence;
use super::{
    apply_failure,
    artifact_authentication::AuthenticatedInputs,
    operation_failure::OperationFailure,
    train_step_request,
    verb_publication::{self, PreparedOutcome, PublishedMembers, StateVerb, VerbContext},
};

/// Every train-step input after authentication and admission.
struct TrainStepInputs<'a> {
    parameters: Input<'a>,
    state: SourceState<'a>,
    freeze: Input<'a>,
    input: &'a ArtifactReference,
    target: &'a ArtifactReference,
    initialization: InitializationRecord,
    frozen_ordinals: Vec<u64>,
    sources: GraphSources<'a>,
}

/// Prepares one admitted train-step request on its resolved runtime route, recording the source
/// state configuration it admits in `verb`; the dispatcher publishes the outcome.
pub(super) fn prepare(verb: &mut StateVerb<'_>) -> PreparedOutcome {
    let VerbContext {
        request,
        authenticated,
        runtime_route,
        ..
    } = verb.context;
    let admission = train_step_request::admit(request).map_err(OperationFailure::usage)?;
    if let Some(role) = admission.unserved_role {
        return Err(OperationFailure::unimplemented(format!(
            "the train-step {role} role is not served by the CubeCL engine yet"
        )));
    }
    runtime_adapter::require_compiled_route(runtime_route)?;
    let configuration = admission.configuration;
    let inputs = admit_inputs(request, authenticated, &configuration)?;
    let execution = request.requested_execution();
    for dtype in [execution.storage_dtype(), execution.master_dtype()] {
        capability_admission::admit(runtime_route, CapabilityRequirement::Storage(dtype))?;
    }
    let product =
        capability_admission::run_state_verb(runtime_route, configuration, &inputs, verb)?;
    publication(request, &inputs, product)
}

/// Joins the complete declared inputs before runtime state adoption.
fn admit_inputs<'a>(
    request: &'a EngineRequest,
    authenticated: &'a AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<TrainStepInputs<'a>, OperationFailure> {
    let training = apply_inputs::admit_training_state(request, authenticated, configuration)?;
    let input_reference =
        apply_inputs::authenticated_input(request, authenticated, "input")?.reference;
    let target_reference =
        apply_inputs::authenticated_input(request, authenticated, "target")?.reference;
    let sources = graph_tensors::sources(request, authenticated, configuration, true)?;
    Ok(TrainStepInputs {
        parameters: training.parameters,
        state: training.state,
        initialization: training.initialization,
        frozen_ordinals: training.frozen_ordinals,
        input: input_reference,
        target: target_reference,
        sources,
        freeze: training.freeze,
    })
}

/// What the gradient snapshot record binds besides the gradients themselves.
struct SnapshotContext<'a> {
    request: &'a EngineRequest,
    authenticated: &'a AuthenticatedInputs,
    source: Option<&'a SourceContext>,
    runtime_route: CubeClRuntimeRoute,
}

/// The incoming-generation outputs, their snapshot record and the dumped next state.
struct TrainStepProduct {
    members: PublishedMembers,
    snapshot: ProtocolJsonValue,
    generation: String,
    next: NextState,
}

impl capability_admission::StateRun for TrainStepInputs<'_> {
    type Product = TrainStepProduct;

    fn run(
        &self,
        device: &cubecl::Device,
        configuration: AdmittedConfiguration,
        verb: &mut StateVerb<'_>,
    ) -> Result<Self::Product, OperationFailure> {
        let inputs = self;
        let context = SnapshotContext {
            request: verb.context.request,
            source: verb.context.source,
            authenticated: verb.context.authenticated,
            runtime_route: verb.context.runtime_route,
        };
        let freeze = OptimizerFreezeSelection::new(
            configuration.model_configuration(),
            &inputs.frozen_ordinals,
        )
        .map_err(apply_failure::step)?;
        let mut training = optimizer_transaction::load_consumed_training(
            device,
            configuration,
            inputs.initialization.clone(),
            (context.request, context.authenticated),
            inputs.parameters,
            inputs.state,
        )?;
        verb.admitted_source_configuration =
            Some(optimizer_transaction::source_configuration(&training)?);
        let producer = snapshot_producer::actual(context.source, context.runtime_route)?;
        let generation = training
            .engine()
            .parameter_generation_id()
            .as_str()
            .to_owned();
        let fingerprint = optimizer_transaction::source_fingerprint(training.engine())?
            .as_str()
            .to_owned();
        let identity = transaction(training.configuration(), inputs, &generation);
        let next_generation = phase_authority::next_generation(&identity)?;
        let (members, snapshot, result) = graph_phase(
            &mut training,
            &inputs.sources,
            &context,
            (&generation, &fingerprint),
            producer,
        )?;
        let next = optimizer_transaction::update(
            &mut training,
            result.gradient_registry(),
            &freeze,
            next_generation,
        )?;
        Ok(TrainStepProduct {
            members,
            snapshot,
            generation,
            next,
        })
    }
}

/// Runs the target-free forward and the backward on the incoming generation and projects the
/// output, backward output, gradient snapshot and its `gradient_snapshot_v1` record.
fn graph_phase(
    training: &mut CubeClTrainingState,
    sources: &GraphSources<'_>,
    context: &SnapshotContext<'_>,
    (generation, fingerprint): (&str, &str),
    producer: ProtocolJsonValue,
) -> Result<
    (
        PublishedMembers,
        ProtocolJsonValue,
        CubeClGraphBackwardResult,
    ),
    OperationFailure,
> {
    let target = sources
        .target
        .as_ref()
        .ok_or_else(|| OperationFailure::usage("train-step requires a target"))?;
    let prediction = training.forward(
        &sources.input.shape,
        &sources.input.values,
        sources.batch_identity,
    )?;
    let result = training.backward(&prediction, &target.view(), sources.batch_identity)?;
    let bfloat16 = graph_tensors::stores_bfloat16(training.configuration());
    let output = graph_tensors::pack(vec![graph_tensors::activation_record(
        "output",
        prediction.output_shape(),
        prediction.output_values(),
        bfloat16,
    )?])?;
    let backward_output = graph_tensors::pack(vec![
        graph_tensors::activation_record(
            "input_gradient",
            result.input_gradient_shape(),
            result.input_gradient_values(),
            bfloat16,
        )?,
        graph_tensors::loss_record(result.loss())?,
    ])?;
    let gradients = graph_tensors::gradient_records(result.gradient_registry())?;
    let gradient_snapshot = graph_tensors::pack(gradients)?;
    let artifact = verb_publication::declared_output(
        context.request,
        "gradient_snapshot",
        &gradient_snapshot,
    )?;
    let snapshot = gradient_snapshot::project(
        context.request,
        training.configuration(),
        GradientSnapshotBinding {
            generation,
            fingerprint,
            payload: &gradient_snapshot,
            artifact: &artifact,
        },
        producer,
    )?;
    let members = vec![
        kamerton_runner_support::PublishedMember::new("output", output),
        kamerton_runner_support::PublishedMember::new("backward_output", backward_output),
        kamerton_runner_support::PublishedMember::with_sha256(
            "gradient_snapshot",
            gradient_snapshot,
            artifact.sha256().to_owned(),
        ),
    ];
    Ok((members, snapshot, result))
}

fn transaction<'a>(
    configuration: &'a AdmittedConfiguration,
    inputs: &'a TrainStepInputs<'a>,
    generation: &'a str,
) -> TransactionIdentity<'a> {
    TransactionIdentity {
        configuration_sha256: configuration.configuration_sha256(),
        source_generation: generation,
        input: (inputs.input.byte_count(), inputs.input.sha256()),
        target: (inputs.target.byte_count(), inputs.target.sha256()),
        frozen_ordinals: &inputs.frozen_ordinals,
    }
}

fn publication(
    request: &EngineRequest,
    inputs: &TrainStepInputs<'_>,
    product: TrainStepProduct,
) -> PreparedOutcome {
    let published = optimizer_transaction::publication(
        request,
        &Before {
            parameters: inputs.parameters.reference,
            source: inputs.state,
            generation: &product.generation,
            freeze: inputs.freeze.reference,
            updates: 1,
        },
        product.next,
    )?;
    let mut members = product.members;
    members.extend(published.members);
    Ok((
        members,
        update_evidence::provenance(
            vec![product.snapshot],
            published.evidence,
            &published.source_configuration,
        ),
    ))
}
