//! Actual isolated native optimizer applies from authenticated retained source authority.
//! No synthetic ordinary producer report or numerical success verdict.

use super::super::optimizer::native_optimizer::PreparedOptimizerStep;
use super::super::optimizer::optimizer_parameter_source::RegistryParameterSource;
use super::selftest_case::{self, RetainedArtifact};
use super::selftest_fixture::{FixtureInventory, array, field, json, text};
use crate::configuration::{
    AdmittedConfiguration, InitializationRecord, OptimizerVariant, ParameterShapePlan,
};
use crate::{engine, optimizer};
use kamerton_contracts::v1::ProtocolJsonValue;

#[cfg(test)]
mod when_retained_optimizer_applies_are_executed_tests;

pub(in crate::runner) struct OptimizerObservation {
    pub(in crate::runner) mode: String,
    pub(in crate::runner) variant: OptimizerVariant,
    pub(in crate::runner) apply_number: u64,
    pub(in crate::runner) members: [Vec<u8>; 4],
}

#[cfg(test)]
pub(in crate::runner) fn execute(
    inventory: &FixtureInventory,
) -> Result<Vec<OptimizerObservation>, String> {
    let mut rows = Vec::new();
    for row in inventory.route_rows("optimizer_apply_kat")? {
        rows.extend(execute_row(inventory, &row)?);
    }
    require_complete(&rows)?;
    Ok(rows)
}

pub(in crate::runner) fn execute_row(
    inventory: &FixtureInventory,
    row: &ProtocolJsonValue,
) -> Result<Vec<OptimizerObservation>, String> {
    let mut rows = Vec::new();
    let input = json(inventory.bytes(text(field(row, "input_sha256")?)?)?)?;
    let mode = text(field(&input, "numeric_mode")?)?;
    selftest_case::profile(mode)?;
    let references = array(field(&input, "source_case_manifests")?)?;
    if references.len() != 2 {
        return Err("rust_educational optimizer manifest closure differs".into());
    }
    for (reference, variant) in references.iter().zip([
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ]) {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        let configuration = selftest_case::configuration(inventory, &manifest)?;
        if text(field(&manifest, "numeric_mode")?)? != mode
            || configuration
                .optimizer_configuration()
                .ok_or("optimizer absent")?
                .optimizer_variant()
                != variant
        {
            return Err("rust_educational optimizer source mode or variant order differs".into());
        }
        for apply_number in 1..=4 {
            rows.push(OptimizerObservation {
                mode: mode.into(),
                variant,
                apply_number,
                members: run(inventory, &manifest, apply_number)?,
            });
        }
    }
    require_selected(&rows, mode)?;
    Ok(rows)
}

#[cfg(test)]
pub(in crate::runner) fn require_complete(rows: &[OptimizerObservation]) -> Result<(), String> {
    if rows.len() != 16 {
        return Err("rust_educational optimizer observation closure differs".into());
    }
    for mode in ["bf16", "fp32"] {
        let selected = rows
            .iter()
            .filter(|row| row.mode == mode)
            .collect::<Vec<_>>();
        require_rows(&selected, mode)?;
    }
    Ok(())
}

pub(in crate::runner) fn require_selected(
    rows: &[OptimizerObservation],
    mode: &str,
) -> Result<(), String> {
    require_rows(&rows.iter().collect::<Vec<_>>(), mode)
}

fn require_rows(rows: &[&OptimizerObservation], mode: &str) -> Result<(), String> {
    if rows.len() != 8 {
        return Err("rust_educational selected optimizer closure differs".into());
    }
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        for apply_number in 1..=4 {
            let matches = rows
                .iter()
                .filter(|row| {
                    row.mode == mode && row.variant == variant && row.apply_number == apply_number
                })
                .collect::<Vec<_>>();
            if matches.len() != 1 || matches[0].members.iter().any(Vec::is_empty) {
                return Err(
                    "rust_educational optimizer complete mode/variant/apply closure differs".into(),
                );
            }
        }
    }
    Ok(())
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
        index: u64,
    ) -> Result<Self, String> {
        let leaf = |suffix| {
            RetainedArtifact::load(inventory, manifest, &format!("apply{index:02}_{suffix}"))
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
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    index: u64,
) -> Result<[Vec<u8>; 4], String> {
    let configuration = selftest_case::configuration(inventory, manifest)?;
    let sources = ApplySources::load(inventory, manifest, index)?;
    let descriptor = json(&sources.descriptor.bytes)?;
    let generation = text(field(&descriptor, "parameter_generation_id")?)?;
    let mut owner = engine::capture_parameters(
        configuration.model_configuration(),
        &sources.parameters.bytes,
        sources.parameters.bytes.len() as u64,
        sources.parameters.reference.sha256(),
    )
    .map_err(|error| error.to_string())?
    .with_authenticated_generation(
        engine::ParameterGenerationId::parse(generation).map_err(|error| error.to_string())?,
    );
    let initialization = RetainedArtifact::load(inventory, manifest, "initialization_record")?;
    let initialization = InitializationRecord::admit(
        &initialization.bytes,
        initialization.bytes.len() as u64,
        initialization.reference.sha256(),
        configuration.model_configuration(),
    )
    .map_err(|error| error.to_string())?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let mut state = load_starting_state(&sources, &configuration, &plan, &owner, &initialization)?;
    if state.optimizer_state().cohort_ages().update_count() != index - 1 {
        return Err("rust_educational optimizer source update count differs".into());
    }
    let gradients = super::super::optimizer::apply_gradients::SnapshotGradients::admit(
        plan,
        owner.parameter_generation_id().into(),
        &sources.gradients.bytes,
    )
    .map_err(|error| error.to_string())?;
    let input = RetainedArtifact::load(inventory, manifest, "logical_input")?;
    let target = RetainedArtifact::load(inventory, manifest, "logical_target")?;
    let phase =
        super::super::optimizer::optimizer_phase_identity::OptimizerPhaseIdentity::from_snapshot(
            &configuration,
            owner
                .parameter_registry()
                .parameter_fingerprint_sha256()
                .into(),
            &input.reference,
            &target.reference,
        )
        .map_err(|error| error.to_string())?;
    let freeze = super::super::training::training_freeze::admit(&sources.freeze.bytes, &plan)
        .map_err(|error| error.to_string())?;
    PreparedOptimizerStep::prepare_bound(
        &owner,
        &state,
        &configuration,
        (&gradients.source(), &phase),
        &freeze,
        &initialization,
    )
    .and_then(|candidate| candidate.adopt(&mut owner, &mut state))
    .map_err(|error| error.to_string())?;
    if state.optimizer_state().cohort_ages().update_count() != index {
        return Err("rust_educational optimizer observed update count differs".into());
    }
    publish_observation(
        inventory,
        manifest,
        index,
        &configuration,
        &initialization,
        &owner,
        &state,
    )
}

fn load_starting_state(
    sources: &ApplySources,
    configuration: &AdmittedConfiguration,
    plan: &ParameterShapePlan,
    owner: &engine::InitializedEngine,
    initialization: &InitializationRecord,
) -> Result<optimizer::OptimizerStateAndLedger, String> {
    let source = RegistryParameterSource::new(owner.parameter_registry());
    let bindings = optimizer::OptimizerStateBindings::new(plan, configuration, &source)
        .map_err(|error| error.to_string())?;
    let payloads = optimizer::OptimizerStateArtifactPayloads::capture(
        &sources.descriptor.bytes,
        &sources.tensorpack.bytes,
        &sources.ledger.bytes,
    )
    .map_err(|error| error.to_string())?;
    optimizer::load_state(
        &bindings,
        &payloads,
        sources.descriptor.bytes.len() as u64,
        sources.descriptor.reference.sha256(),
        initialization,
    )
    .map_err(|error| error.to_string())
}

fn publish_observation(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    index: u64,
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
    owner: &engine::InitializedEngine,
    state: &optimizer::OptimizerStateAndLedger,
) -> Result<[Vec<u8>; 4], String> {
    let parameters = engine::dump_state(owner, configuration.model_configuration())
        .map_err(|error| error.to_string())?
        .into_parts()
        .0;
    let optimizer = super::super::optimizer::native_optimizer::dump_optimizer(
        owner.parameter_registry(),
        state,
        configuration,
        initialization,
    )
    .map_err(|error| error.to_string())?;
    let (descriptor, tensorpack, ledger) = optimizer.into_parts();
    let members = [parameters, descriptor, tensorpack, ledger];
    for (member, suffix) in [0, 2]
        .into_iter()
        .zip(["parameters", "optimizer_state_tensorpack"])
    {
        let expected = RetainedArtifact::load(
            inventory,
            manifest,
            &format!("apply{index:02}_next_{suffix}"),
        )?;
        selftest_case::require_inventory(&expected.bytes, &members[member])?;
    }
    Ok(members)
}
