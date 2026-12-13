//! Report-neutral optimizer KAT execution through authenticated ordinary native transactions.
//!
//! Each retained apply has independent starting parameters, state, ledger, gradients and freeze
//! selection. Loading those pinned sources is not a reconstructed producer report or fake ledger.
//! No answer is generated from the candidate, and engine-private generations are not compared
//! byte-for-byte against another producer's descriptor.
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord, OptimizerVariant};
use kamerton_contracts::v1::{ExecutionConfiguration, ProtocolJsonValue};

use crate::optimizer::OptimizerFreezeSelection;
use crate::{CubeClParameterGenerationId, CubeClTrainingState, capture_training_parameters};

use super::operation_failure::OperationFailure;
use super::optimizer_transaction::{self, SourceState};
use super::phase_authority::{self, TransactionIdentity};
use super::selftest_case::{self, RetainedArtifact, artifact};
use super::selftest_fixture::{FixtureInventory, array, field, json, text};
use super::update_evidence;

#[cfg(test)]
#[path = "selftest_optimizer/when_optimizer_fixture_is_executed_tests.rs"]
mod when_optimizer_fixture_is_executed_tests;
#[cfg(all(test, feature = "hip"))]
#[path = "selftest_optimizer/when_optimizer_reference_is_judged_tests.rs"]
mod when_optimizer_reference_is_judged_tests;

pub(super) struct OptimizerApplyExecution {
    pub(super) variant: OptimizerVariant,
    pub(super) apply_number: u64,
    pub(super) members: [Vec<u8>; 4],
}

pub(super) fn execute(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    input: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<Vec<OptimizerApplyExecution>, OperationFailure> {
    let manifests = array(field(input, "source_case_manifests")?)?;
    if manifests.len() != 2 || text(field(input, "numeric_mode")?)? != execution.compute_dtype() {
        return Err(OperationFailure::io(
            "optimizer fixture source/route binding differs",
        ));
    }
    let mut observed = Vec::new();
    let mut variants = Vec::new();
    for reference in manifests {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        let configuration = selftest_case::configuration(inventory, &manifest, execution)?;
        let variant = configuration
            .optimizer_configuration()
            .ok_or_else(|| OperationFailure::io("optimizer fixture configuration is absent"))?
            .optimizer_variant();
        variants.push(variant);
        for apply_number in 1..=4 {
            let members = run(
                device,
                inventory,
                &manifest,
                selftest_case::configuration(inventory, &manifest, execution)?,
                apply_number,
            )?;
            observed.push(OptimizerApplyExecution {
                variant,
                apply_number,
                members,
            });
        }
    }
    if variants
        != [
            OptimizerVariant::AdamW32,
            OptimizerVariant::HybridBlockwiseAdamW8Bit,
        ]
    {
        return Err(OperationFailure::io(
            "optimizer fixture variant order differs",
        ));
    }
    Ok(observed)
}

struct ApplySources {
    parameters: RetainedArtifact,
    descriptor: RetainedArtifact,
    tensorpack: RetainedArtifact,
    ledger: RetainedArtifact,
    gradients: RetainedArtifact,
    freeze: RetainedArtifact,
}

impl ApplySources {
    fn load(
        inventory: &FixtureInventory,
        manifest: &ProtocolJsonValue,
        apply_number: u64,
    ) -> Result<Self, OperationFailure> {
        let leaf = |suffix| {
            RetainedArtifact::load(
                inventory,
                manifest,
                &format!("apply{apply_number:02}_{suffix}"),
            )
        };
        Ok(Self {
            parameters: leaf("starting_parameters")?,
            descriptor: leaf("starting_optimizer_state")?,
            tensorpack: leaf("starting_optimizer_state_tensorpack")?,
            ledger: leaf("starting_neuron_reset_ledger")?,
            gradients: leaf("expected_gradient_snapshot")?,
            freeze: leaf("freeze_selection")?,
        })
    }
}

fn run(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    configuration: AdmittedConfiguration,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], OperationFailure> {
    let sources = ApplySources::load(inventory, manifest, apply_number)?;
    let generation =
        update_evidence::descriptor_member(&sources.descriptor.bytes, "parameter_generation_id")?;
    let parsed_generation = CubeClParameterGenerationId::parse(&generation)
        .ok_or_else(|| OperationFailure::io("retained generation is not a SHA-256"))?;
    let engine = capture_training_parameters(
        device,
        &configuration,
        sources.parameters.input().artifact(),
        parsed_generation,
    )?;
    let record = RetainedArtifact::load(inventory, manifest, "initialization_record")?;
    let (bytes, count, digest) = record.input().artifact();
    let initialization =
        InitializationRecord::admit(bytes, count, digest, configuration.model_configuration())
            .map_err(OperationFailure::io)?;
    let mut training = optimizer_transaction::load_training(
        configuration,
        initialization,
        engine,
        SourceState {
            descriptor: sources.descriptor.input(),
            tensorpack: sources.tensorpack.input(),
            ledger: sources.ledger.input(),
        },
    )?;
    let next = step(&mut training, manifest, &sources, &generation)?;
    if update_evidence::update_count(&next[2])? != apply_number
        || update_evidence::update_count(&sources.tensorpack.bytes)? != apply_number - 1
    {
        return Err(OperationFailure::failed(
            "executed optimizer fixture count differs",
        ));
    }
    Ok(next)
}

fn step(
    training: &mut CubeClTrainingState,
    manifest: &ProtocolJsonValue,
    sources: &ApplySources,
    generation: &str,
) -> Result<[Vec<u8>; 4], OperationFailure> {
    let gradients =
        crate::adopt_gradient_snapshot(training.engine(), sources.gradients.input().artifact())?;
    let ordinals = super::apply_inputs::freeze_ordinals(&sources.freeze.bytes)
        .map_err(OperationFailure::io)?;
    let freeze =
        OptimizerFreezeSelection::new(training.configuration().model_configuration(), &ordinals)
            .map_err(OperationFailure::io)?;
    let input = artifact(manifest, "logical_input")?;
    let target = artifact(manifest, "logical_target")?;
    let identity = TransactionIdentity {
        configuration_sha256: training.configuration().configuration_sha256(),
        source_generation: generation,
        input: (
            text(field(input, "byte_count")?)?,
            text(field(input, "sha256")?)?,
        ),
        target: (
            text(field(target, "byte_count")?)?,
            text(field(target, "sha256")?)?,
        ),
        frozen_ordinals: &ordinals,
    };
    optimizer_transaction::update(
        training,
        &gradients,
        &freeze,
        phase_authority::next_generation(&identity)?,
    )
    .map(optimizer_transaction::NextState::into_members)
}
