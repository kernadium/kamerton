//! The optimizer transaction `apply-optimizer` and `train-step` share (OPT-STATE-001
//! `transaction_and_refusal`, PROTOCOL-001 `update_evidence`).
//!
//! The authenticated source state is loaded for the captured parameters and adopted with its
//! initialization lineage; one update runs under the runner's next generation; the next state is
//! dumped; and the four next-state members publish with evidence binding both sides. The update
//! count must advance exactly once, and the source descriptor's configuration digest is preserved.
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

use crate::CubeClParameterGenerationId;
use crate::optimizer::{
    OptimizerFreezeSelection, OptimizerStateLoadArtifacts,
    dump_state_with_update_count as dump_optimizer_state_with_update_count, load_state,
};
use crate::{
    CubeClGradientRegistry, CubeClOptimizerAllocationPort, CubeClTrainingState,
    InitializedCubeClEngine, dump_state,
};
use kamerton_runner_support::PublishedMember;

use super::apply_failure;
use super::apply_inputs::Input;
use super::operation_failure::OperationFailure;
use super::update_evidence::{self, StateSide};
use super::verb_publication::{self, PublishedMembers};
use super::{
    artifact_authentication::AuthenticatedInputs, initial_state, last_reset_event, state_report,
};

/// The authenticated source optimizer state: descriptor, state TensorPack and ledger.
#[derive(Clone, Copy)]
pub(super) struct SourceState<'a> {
    pub(super) descriptor: Input<'a>,
    pub(super) tensorpack: Input<'a>,
    pub(super) ledger: Input<'a>,
}

/// Requires the exact fingerprint authenticated when external parameter bytes were captured.
/// A resident, mutated engine cannot publish a stale fingerprint through source-side evidence.
pub(super) fn source_fingerprint(
    engine: &InitializedCubeClEngine,
) -> Result<&CubeClParameterGenerationId, OperationFailure> {
    engine.parameter_fingerprint().ok_or_else(|| {
        OperationFailure::failed("resident parameter fingerprint requires external materialization")
    })
}

/// Returns the source identity retained by the fully authenticated optimizer-state owner.
pub(super) fn source_configuration(
    training: &CubeClTrainingState,
) -> Result<String, OperationFailure> {
    training
        .optimizer_state()
        .source_state_configuration_sha256()
        .map(str::to_owned)
        .ok_or_else(|| OperationFailure::failed("admitted source configuration absent"))
}

/// Captures and loads a consumer's authenticated initial or producer-bound training state.
pub(super) fn load_consumed_training(
    device: &cubecl::Device,
    configuration: AdmittedConfiguration,
    initialization: InitializationRecord,
    (request, authenticated): (&EngineRequest, &AuthenticatedInputs),
    parameters: Input<'_>,
    source: SourceState<'_>,
) -> Result<CubeClTrainingState, OperationFailure> {
    let generation =
        update_evidence::descriptor_member(source.descriptor.bytes, "parameter_generation_id")?;
    let reported = state_report::join(request, authenticated, &generation)?;
    let engine = if reported {
        let generation = CubeClParameterGenerationId::parse(&generation)
            .ok_or_else(|| OperationFailure::io("state generation is not a SHA-256"))?;
        crate::capture_training_parameters(
            device,
            &configuration,
            parameters.artifact(),
            generation,
        )?
    } else {
        let (bytes, count, digest) = parameters.artifact();
        crate::capture_parameters(device, &configuration, bytes, count, digest)?
    };
    if !reported && generation != source_fingerprint(&engine)?.as_str() {
        return Err(OperationFailure::usage(
            "a later training state requires its parameter_state_report producer report",
        ));
    }
    let training = load_training(configuration, initialization, engine, source)?;
    if !reported {
        initial_state::require_initial_state(
            &training,
            &initial_state::ConsumedState {
                parameters: parameters.reference,
                state_tensorpack: source.tensorpack.reference,
                state_bytes: source.tensorpack.bytes,
            },
        )?;
    }
    last_reset_event::require_bound(
        last_reset_event::supplied(request, authenticated)?,
        &training,
        source.ledger.reference,
    )?;
    Ok(training)
}

/// Loads `source` for the captured `engine` and adopts it under the initialization lineage.
pub(super) fn load_training(
    configuration: AdmittedConfiguration,
    initialization: InitializationRecord,
    engine: InitializedCubeClEngine,
    source: SourceState<'_>,
) -> Result<CubeClTrainingState, OperationFailure> {
    let (state, ledger) = {
        let port = CubeClOptimizerAllocationPort::new(&engine);
        let (bytes, byte_count, sha256) = source.descriptor.artifact();
        let artifacts = OptimizerStateLoadArtifacts::new(
            bytes,
            source.tensorpack.bytes,
            source.ledger.bytes,
            byte_count,
            sha256,
        );
        load_state(
            &configuration,
            engine.parameter_registry(),
            artifacts,
            &port,
        )
        .map_err(apply_failure::load)?
        .into_parts()
    };
    CubeClTrainingState::new(configuration, initialization, engine, state, ledger)
        .map_err(apply_failure::adoption)
}

/// Applies one update from `gradients` under `next_generation`, then dumps the next state.
pub(super) fn update(
    training: &mut CubeClTrainingState,
    gradients: &CubeClGradientRegistry,
    freeze: &OptimizerFreezeSelection,
    next_generation: CubeClParameterGenerationId,
) -> Result<NextState, OperationFailure> {
    adopt_update(training, gradients, freeze, &next_generation)?;
    dump_next(training, next_generation)
}

/// Adopts a fully validated private device candidate without serializing resident state.
pub(super) fn adopt_update(
    training: &mut CubeClTrainingState,
    gradients: &CubeClGradientRegistry<impl Sized>,
    freeze: &OptimizerFreezeSelection,
    next_generation: &CubeClParameterGenerationId,
) -> Result<(), OperationFailure> {
    let step = training
        .prepare_optimizer_step(gradients, freeze, next_generation)
        .map_err(apply_failure::adoption)?;
    training
        .adopt_optimizer_step(step)
        .map_err(apply_failure::adoption)
}

/// Dumps the adopted next state of `training`, which the runner minted as `next_generation`.
pub(super) fn dump_next(
    training: &CubeClTrainingState,
    next_generation: CubeClParameterGenerationId,
) -> Result<NextState, OperationFailure> {
    let (parameters, parameter_artifact) = dump_state(training.engine())?.into_parts();
    let port = CubeClOptimizerAllocationPort::new(training.engine());
    let (optimizer_dump, update_count) = dump_optimizer_state_with_update_count(
        training.configuration(),
        training.engine().parameter_registry(),
        training.optimizer_state(),
        training.neuron_reset_ledger(),
        &port,
    )
    .map_err(apply_failure::dump)?;
    let optimizer = optimizer_dump.into_parts_with_member_sha256s();
    Ok(NextState {
        parameters,
        parameters_sha256: parameter_artifact.sha256().to_owned(),
        descriptor: optimizer.descriptor_bytes,
        descriptor_sha256: optimizer.descriptor_sha256,
        tensorpack: optimizer.state_tensorpack_bytes,
        tensorpack_sha256: optimizer.state_tensorpack_sha256,
        ledger: optimizer.neuron_reset_ledger_bytes,
        ledger_sha256: optimizer.neuron_reset_ledger_sha256,
        update_count,
        generation: next_generation,
    })
}

/// The dumped next state and the generation the runner minted for it.
pub(super) struct NextState {
    parameters: Vec<u8>,
    parameters_sha256: String,
    descriptor: Vec<u8>,
    descriptor_sha256: String,
    tensorpack: Vec<u8>,
    tensorpack_sha256: String,
    ledger: Vec<u8>,
    ledger_sha256: String,
    update_count: u64,
    generation: CubeClParameterGenerationId,
}

impl NextState {
    /// Transfers actual materialized members in the ordinary publication order.
    pub(super) fn into_members(self) -> [Vec<u8>; 4] {
        [
            self.parameters,
            self.descriptor,
            self.tensorpack,
            self.ledger,
        ]
    }

    /// Materializes the four next-state publication members with their pre-computed digests.
    fn into_published_members(self) -> PublishedMembers {
        vec![
            PublishedMember::with_sha256(
                "next_parameters",
                self.parameters,
                self.parameters_sha256,
            ),
            PublishedMember::with_sha256(
                "next_optimizer_state",
                self.descriptor,
                self.descriptor_sha256,
            ),
            PublishedMember::with_sha256(
                "next_optimizer_state_tensorpack",
                self.tensorpack,
                self.tensorpack_sha256,
            ),
            PublishedMember::with_sha256(
                "next_neuron_reset_ledger",
                self.ledger,
                self.ledger_sha256,
            ),
        ]
    }
}

/// The consumed state the evidence's before side binds.
pub(super) struct Before<'a> {
    pub(super) parameters: &'a ArtifactReference,
    pub(super) source: SourceState<'a>,
    pub(super) generation: &'a str,
    pub(super) freeze: &'a ArtifactReference,
    /// The number of updates between the consumed and the next state.
    pub(super) updates: u64,
}

/// Authenticated before-side identities and scalars, without retaining a second state payload.
pub(super) struct BeforeIdentity {
    artifacts: [ArtifactReference; 4],
    generation: String,
    freeze: ArtifactReference,
    update_count: u64,
    source_configuration: String,
}

impl BeforeIdentity {
    pub(super) fn capture(before: &Before<'_>) -> Result<Self, OperationFailure> {
        Ok(Self {
            artifacts: [
                before.parameters.clone(),
                before.source.tensorpack.reference.clone(),
                before.source.descriptor.reference.clone(),
                before.source.ledger.reference.clone(),
            ],
            generation: before.generation.to_owned(),
            freeze: before.freeze.clone(),
            update_count: update_evidence::update_count_with_sha256(
                before.source.tensorpack.bytes,
                before.source.tensorpack.reference.sha256(),
            )?,
            source_configuration: update_evidence::descriptor_configuration(
                before.source.descriptor.bytes,
            )?,
        })
    }

    pub(super) fn source_configuration(&self) -> &str {
        &self.source_configuration
    }

    pub(super) const fn update_count(&self) -> u64 {
        self.update_count
    }
}

/// The four next-state members in production order, the update evidence and the source digest.
pub(super) struct Publication {
    pub(super) members: PublishedMembers,
    pub(super) evidence: ProtocolJsonValue,
    pub(super) source_configuration: String,
}

/// Binds the next state to its declarations and projects the evidence of one update.
pub(super) fn publication(
    request: &EngineRequest,
    before: &Before<'_>,
    next: NextState,
) -> Result<Publication, OperationFailure> {
    publication_from_identity(
        request,
        &BeforeIdentity::capture(before)?,
        before.updates,
        next,
    )
}

/// Projects the same final transaction against before-side facts captured after state admission.
pub(super) fn publication_from_identity(
    request: &EngineRequest,
    before: &BeforeIdentity,
    updates: u64,
    next: NextState,
) -> Result<Publication, OperationFailure> {
    let declared = |role: &str, bytes: &[u8], sha256: &str| {
        verb_publication::declared_output_with_sha256(request, role, bytes.len(), sha256)
    };
    let parameters = declared("next_parameters", &next.parameters, &next.parameters_sha256)?;
    let tensorpack = declared(
        "next_optimizer_state_tensorpack",
        &next.tensorpack,
        &next.tensorpack_sha256,
    )?;
    let descriptor = declared(
        "next_optimizer_state",
        &next.descriptor,
        &next.descriptor_sha256,
    )?;
    let ledger = declared(
        "next_neuron_reset_ledger",
        &next.ledger,
        &next.ledger_sha256,
    )?;
    let after_count = next.update_count;
    if before.update_count.checked_add(updates) != Some(after_count) {
        return Err(OperationFailure::failed(
            "the update count did not advance exactly once per update",
        ));
    }
    let evidence = update_evidence::project(
        &StateSide {
            artifacts: before.artifacts.each_ref(),
            generation: &before.generation,
            update_count: before.update_count,
        },
        &StateSide {
            artifacts: [&parameters, &tensorpack, &descriptor, &ledger],
            generation: next.generation.as_str(),
            update_count: after_count,
        },
        &before.freeze,
    );
    Ok(Publication {
        members: next.into_published_members(),
        evidence,
        source_configuration: before.source_configuration.clone(),
    })
}

/// Binds one reset's next state and produced event to their declarations. A reset carries no
/// update evidence and leaves the update count unchanged; the event's post-reset ledger must be
/// the published next ledger.
pub(super) fn reset_publication(
    request: &EngineRequest,
    source: SourceState<'_>,
    next: NextState,
    (event, post_ledger_sha256): (Vec<u8>, &str),
) -> Result<Publication, OperationFailure> {
    let ledger = verb_publication::declared_output_with_sha256(
        request,
        "next_neuron_reset_ledger",
        next.ledger.len(),
        &next.ledger_sha256,
    )?;
    if update_evidence::update_count_with_sha256(
        source.tensorpack.bytes,
        source.tensorpack.reference.sha256(),
    )? != next.update_count
    {
        return Err(OperationFailure::failed(
            "the reset changed the update count",
        ));
    }
    if ledger.sha256() != post_ledger_sha256 {
        return Err(OperationFailure::failed(
            "the event's post-reset ledger is not the published next ledger",
        ));
    }
    let mut members = next.into_published_members();
    members.push(PublishedMember::new("neuron_reset_event", event));
    Ok(Publication {
        members,
        evidence: ProtocolJsonValue::Null,
        source_configuration: update_evidence::descriptor_configuration(source.descriptor.bytes)?,
    })
}
