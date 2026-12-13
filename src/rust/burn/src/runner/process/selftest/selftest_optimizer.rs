//! Actual native optimizer observations from pinned sources, never a numerical verdict.
//! Independent retained authority is not a manufactured ordinary producer report.

use kamerton_configuration::{
    InitializationRecord, OptimizerVariant, decode_optimizer_state_artifact,
};
use kamerton_contracts::v1::{ProtocolJsonValue, decode_freeze_ordinals};

use crate::engine::{BurnParameterGenerationId, capture_parameters, import_gradients};
use crate::runner::{BurnOptimizerStateLoadArtifacts, BurnTrainingState, load_optimizer_state};

#[cfg(test)]
use super::selftest_case::artifact;
use super::selftest_case::{self, RetainedArtifact, load_artifact};
use super::selftest_execution::SelftestExecutionError;
use super::selftest_fixture::{FixtureInventory, array, field, json, text};

#[cfg(test)]
#[path = "selftest_optimizer/when_retained_optimizer_applies_are_executed_tests.rs"]
mod when_retained_optimizer_applies_are_executed_tests;

pub(super) struct OptimizerObservation {
    pub(super) variant: OptimizerVariant,
    pub(super) apply_number: u64,
    pub(super) members: [Vec<u8>; 4],
    diagnostics: kamerton_diagnostics::DiagnosticInspection,
    expected: [Vec<u8>; 4],
}

pub(super) fn admit_sources(inventory: &FixtureInventory) -> Result<(), String> {
    let row = inventory.route_row("optimizer_apply_kat")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let references = array(field(&input, "source_case_manifests")?)?;
    if references.len() != 2
        || text(field(&input, "numeric_mode")?)? != inventory.execution.compute_dtype()
    {
        return Err("Burn optimizer fixture source closure or numeric mode differs".into());
    }
    for reference in references {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        selftest_case::configuration(inventory, &manifest)?;
        selftest_case::batch_identity(inventory, &manifest)?;
        load_artifact(inventory, &manifest, "initialization_record")?;
        for apply_number in 1..=4 {
            ApplySources::load(inventory, &manifest, apply_number)?;
            expected_members(inventory, &manifest, apply_number)?;
        }
    }
    Ok(())
}

pub(super) fn execute(
    inventory: &FixtureInventory,
) -> Result<Vec<OptimizerObservation>, SelftestExecutionError> {
    let row = inventory.route_row("optimizer_apply_kat")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let manifests = array(field(&input, "source_case_manifests")?)?;
    if manifests.len() != 2
        || text(field(&input, "numeric_mode")?)? != inventory.execution.compute_dtype()
    {
        return Err("Burn optimizer fixture source closure or numeric mode differs".into());
    }
    let mut observations = Vec::new();
    for (reference, expected_variant) in manifests.iter().zip([
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ]) {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        let configuration = selftest_case::configuration(inventory, &manifest)?;
        if configuration
            .optimizer_configuration()
            .ok_or("retained optimizer absent")?
            .optimizer_variant()
            != expected_variant
        {
            return Err("Burn optimizer fixture variant order differs".into());
        }
        for apply_number in 1..=4 {
            #[cfg(test)]
            eprintln!(
                "Burn private optimizer phase: {} apply{apply_number} begins",
                expected_variant.identifier()
            );
            let expected = expected_members(inventory, &manifest, apply_number)?;
            let (members, diagnostics) = run(inventory, &manifest, apply_number)?;
            #[cfg(test)]
            eprintln!(
                "Burn private optimizer phase: {} apply{apply_number} state/moments captured",
                expected_variant.identifier()
            );
            observations.push(OptimizerObservation {
                variant: expected_variant,
                apply_number,
                members,
                diagnostics,
                expected,
            });
        }
    }
    require_complete(&observations)?;
    Ok(observations)
}

pub(super) fn require_complete(rows: &[OptimizerObservation]) -> Result<(), String> {
    if rows.len() != 8
        || rows.iter().enumerate().any(|(index, row)| {
            let expected_variant = if index < 4 {
                OptimizerVariant::AdamW32
            } else {
                OptimizerVariant::HybridBlockwiseAdamW8Bit
            };
            row.variant != expected_variant
                || row.apply_number != (index % 4 + 1) as u64
                || row.members.iter().any(Vec::is_empty)
        })
    {
        return Err("Burn optimizer observation closure differs".into());
    }
    for row in rows {
        require_diagnostics(&row.diagnostics)?;
        for member in [0, 2] {
            selftest_case::require_inventory(&row.expected[member], &row.members[member])?;
        }
    }
    Ok(())
}

fn require_diagnostics(
    inspection: &kamerton_diagnostics::DiagnosticInspection,
) -> Result<(), String> {
    use kamerton_diagnostics::DiagnosticEvidenceDisposition::{NoEvidence, Observed};
    let mut moments = 0;
    for metric in inspection.metrics() {
        let field = metric.field().field_id();
        if field.ends_with("per_weight_block.moment_norms") {
            moments += 1;
            if metric.disposition() != Observed {
                return Err("Burn optimizer fixture actual moment evidence absent".into());
            }
        }
        if (field.ends_with("per_weight_block.absolute_mean")
            || field.ends_with("per_weight_block.absolute_max")
            || field.ends_with("per_neuron.gradient_statistics"))
            && metric.disposition() != NoEvidence
        {
            return Err("Burn optimizer fixture invented native reverse evidence".into());
        }
    }
    if moments == 0 {
        return Err("Burn optimizer fixture moment inventory absent".into());
    }
    Ok(())
}

fn expected_members(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], String> {
    let mut members = Vec::new();
    for suffix in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        members.push(
            load_artifact(
                inventory,
                manifest,
                &format!("apply{apply_number:02}_next_{suffix}"),
            )?
            .bytes,
        );
    }
    members
        .try_into()
        .map_err(|_| "Burn expected optimizer state closure differs".into())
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
    ) -> Result<Self, String> {
        let leaf = |suffix| {
            load_artifact(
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
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    apply_number: u64,
) -> Result<([Vec<u8>; 4], kamerton_diagnostics::DiagnosticInspection), SelftestExecutionError> {
    let configuration = selftest_case::configuration(inventory, manifest)?;
    let sources = ApplySources::load(inventory, manifest, apply_number)?;
    let descriptor = decode_optimizer_state_artifact(
        &sources.descriptor.bytes,
        sources.descriptor.bytes.len() as u64,
        sources.descriptor.reference.sha256(),
    )
    .map_err(SelftestExecutionError::typed)?;
    let generation = BurnParameterGenerationId::parse(descriptor.parameter_generation_id())
        .ok_or("retained optimizer generation is malformed")?;
    let (engine, _) = capture_parameters(
        &configuration,
        &sources.parameters.bytes,
        sources.parameters.reference.sha256(),
        Some(generation),
    )
    .map_err(SelftestExecutionError::typed)?;
    let record = load_artifact(inventory, manifest, "initialization_record")?;
    let initialization = InitializationRecord::admit(
        &record.bytes,
        record.bytes.len() as u64,
        record.reference.sha256(),
        configuration.model_configuration(),
    )
    .map_err(SelftestExecutionError::typed)?;
    let mut state = BurnTrainingState::new(
        configuration,
        engine,
        initialization,
        record.reference.sha256(),
    )
    .map_err(SelftestExecutionError::typed)?;
    load_optimizer_state(
        &mut state,
        BurnOptimizerStateLoadArtifacts::new(
            &sources.descriptor.bytes,
            &sources.tensorpack.bytes,
            &sources.ledger.bytes,
            sources.descriptor.bytes.len() as u64,
            sources.descriptor.reference.sha256(),
        ),
    )
    .map_err(SelftestExecutionError::typed)?;
    if state.optimizer_state().cohort_ages().update_count_value() != apply_number - 1 {
        return Err("retained optimizer starting count differs".into());
    }
    apply(&mut state, inventory, manifest, &sources)?;
    if state.optimizer_state().cohort_ages().update_count_value() != apply_number {
        return Err("executed optimizer count differs".into());
    }
    let generation = state.engine().parameter_generation_id().clone();
    let captured = crate::runner::diagnostic_snapshot::capture_diagnostic_snapshot(&state)
        .map_err(SelftestExecutionError::typed)?;
    let diagnostics = crate::inspect(captured.inspection_request(state.configuration()))
        .map_err(SelftestExecutionError::typed)?;
    require_diagnostics(&diagnostics)?;
    if state.engine().parameter_generation_id() != &generation
        || state.optimizer_state().cohort_ages().update_count_value() != apply_number
    {
        return Err("Burn optimizer fixture diagnostic capture changed live authority".into());
    }
    let products = super::update_publication::state_products(&state)
        .map_err(|(code, message)| SelftestExecutionError::from_failure(code, message))?;
    let members = products
        .into_iter()
        .map(kamerton_runner_support::PublishedMember::into_bytes)
        .collect::<Vec<_>>();
    let members = members
        .try_into()
        .map_err(|_| SelftestExecutionError::from("Burn optimizer checkpoint closure differs"))?;
    Ok((members, diagnostics))
}

fn apply(
    state: &mut BurnTrainingState,
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    sources: &ApplySources,
) -> Result<(), SelftestExecutionError> {
    let batch = selftest_case::batch_identity(inventory, manifest)?;
    let gradients = import_gradients(
        state.engine(),
        &sources.gradients.bytes,
        sources.gradients.reference.sha256(),
        &batch,
    )
    .map_err(SelftestExecutionError::typed)?;
    let ordinals =
        decode_freeze_ordinals(&sources.freeze.bytes).map_err(|error| format!("{error:?}"))?;
    let freeze = crate::optimizer::OptimizerFreezeSelection::new(
        state.configuration().model_configuration(),
        &ordinals,
        sources.freeze.reference.sha256(),
    )
    .map_err(SelftestExecutionError::typed)?;
    state
        .apply_snapshot_gradients(&gradients, &freeze)
        .map_err(SelftestExecutionError::typed)
}
