//! Valid AdamW32 and hybrid-q8 completed-reset state images.

use std::error::Error;

use kamerton_configuration::{
    AdmittedConfiguration, GraphParameterRole, OptimizerVariant, ParameterKind,
    ParameterShapeDescriptor, ParameterShapePlan, configuration_sha256,
};

use super::super::{
    CompletedResetCohortSnapshot, CompletedResetEventFields, CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot, CompletedResetLedgerEntrySnapshot, CompletedResetLedgerSnapshot,
    CompletedResetMaterialSlice, CompletedResetMomentSnapshot, CompletedResetParameterSnapshot,
    CompletedResetStateFields, CompletedResetStateSnapshot, DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
};
use super::mutation::{binary32_payload, byte_payload};

use crate::test_support::TRAINING;
pub(crate) const ACTION_IDENTITY: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const PRE_GENERATION: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const POST_GENERATION: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const POLICY_IDENTITY: &str = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const INSPECTION_IDENTITY: &str =
    "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
const INTERMEDIATE_INDEX: u64 = 1;
const Q8_BLOCK_SIZE: u64 = 256;
const Q8_THRESHOLD: u64 = 4096;

#[derive(Clone, Copy)]
pub(crate) enum FixtureOptimizer {
    AdamW32,
    HybridQ8,
}

pub(crate) struct CompletedResetFixture {
    pub(crate) configuration: AdmittedConfiguration,
    pub(crate) initialization_record: kamerton_configuration::InitializationRecord,
    pub(crate) plan: DiagnosticResetPlan,
    pub(crate) before: CompletedResetStateSnapshot,
    pub(crate) after: CompletedResetStateSnapshot,
    pub(crate) material: Vec<CompletedResetMaterialSlice>,
}

impl CompletedResetFixture {
    pub(crate) fn new(variant: FixtureOptimizer) -> Result<Self, Box<dyn Error>> {
        let configuration = configuration(variant)?;
        let initialization_record =
            crate::test_support::initialization_record(configuration.model_configuration(), 0x123)?;
        let initialization_identity = initialization_record.sha256()?;
        let plan = DiagnosticResetPlan::authenticated_fixture(
            configuration.configuration_sha256(),
            INSPECTION_IDENTITY,
            POLICY_IDENTITY,
            &[DiagnosticNeuronCoordinate::new(0, INTERMEDIATE_INDEX)],
        );
        let parameter_plan = ParameterShapePlan::new(configuration.model_configuration());
        let material = material(&parameter_plan)?;
        let (before_parameters, after_parameters) =
            parameters(&configuration, &parameter_plan, &material[0])?;
        let before_ledger = ledger(&initialization_identity, &[], b"before-reset-ledger");
        let after_entries = [CompletedResetLedgerEntrySnapshot::new(
            0,
            INTERMEDIATE_INDEX,
            1,
        )];
        let after_ledger = ledger(
            &initialization_identity,
            &after_entries,
            b"after-reset-ledger",
        );
        let event = event(
            &configuration,
            &initialization_identity,
            &material[0],
            before_ledger.canonical_payload().sha256(),
            after_ledger.canonical_payload().sha256(),
        );
        let (before_cohorts, after_cohorts) = cohorts(&configuration);
        let optimizer_id = configuration
            .optimizer_configuration()
            .ok_or("fixture optimizer is missing")?
            .optimizer_variant()
            .identifier();
        let before = state(
            &configuration,
            PRE_GENERATION,
            optimizer_id,
            &before_parameters,
            before_cohorts,
            before_ledger,
            None,
        );
        let after = state(
            &configuration,
            POST_GENERATION,
            optimizer_id,
            &after_parameters,
            after_cohorts,
            after_ledger,
            Some(event),
        );
        Ok(Self {
            configuration,
            initialization_record,
            plan,
            before,
            after,
            material,
        })
    }
}

fn configuration(variant: FixtureOptimizer) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let optimizer = match variant {
        FixtureOptimizer::AdamW32 => "adamw32",
        FixtureOptimizer::HybridQ8 => "hybrid_blockwise_adamw8bit",
    };
    let payload = String::from_utf8(TRAINING.to_vec())?
        .replacen("\"block_count\":3", "\"block_count\":1", 1)
        .replacen("\"intermediate_width\":170", "\"intermediate_width\":64", 1)
        .replacen(
            "\"optimizer_variant\":\"adamw32\"",
            &format!("\"optimizer_variant\":\"{optimizer}\""),
            1,
        )
        .into_bytes();
    let digest = configuration_sha256(&payload);
    Ok(AdmittedConfiguration::admit(
        &payload,
        payload.len() as u64,
        &digest,
    )?)
}

fn material(
    parameter_plan: &ParameterShapePlan,
) -> Result<Vec<CompletedResetMaterialSlice>, Box<dyn Error>> {
    let width = parameter_plan.descriptor(2)?.shape().dimensions()[1] as usize;
    let rows = parameter_plan.descriptor(4)?.shape().dimensions()[0] as usize;
    let up = binary32_payload(&vec![1.25_f32.to_bits(); width]);
    let gate = binary32_payload(&vec![(-0.5_f32).to_bits(); width]);
    let down = binary32_payload(&vec![0.75_f32.to_bits(); rows]);
    let slice = CompletedResetEventSliceSnapshot::new(
        0,
        INTERMEDIATE_INDEX,
        129,
        1,
        up.sha256(),
        gate.sha256(),
        down.sha256(),
    );
    Ok(vec![CompletedResetMaterialSlice::new(
        slice,
        up.clone(),
        gate.clone(),
        down.clone(),
        up.sha256(),
        gate.sha256(),
        down.sha256(),
    )])
}

fn parameters(
    configuration: &AdmittedConfiguration,
    parameter_plan: &ParameterShapePlan,
    material: &CompletedResetMaterialSlice,
) -> Result<
    (
        Vec<CompletedResetParameterSnapshot>,
        Vec<CompletedResetParameterSnapshot>,
    ),
    Box<dyn Error>,
> {
    let variant = configuration
        .optimizer_configuration()
        .ok_or("fixture optimizer is missing")?
        .optimizer_variant();
    let mut before = Vec::new();
    let mut after = Vec::new();
    for parameter_index in 0..parameter_plan.parameter_count() {
        let descriptor = parameter_plan.descriptor(parameter_index)?;
        let count = descriptor.shape().element_count() as usize;
        let before_bits = vec![0.25_f32.to_bits(); count];
        let mut after_bits = before_bits.clone();
        apply_material(&descriptor, &mut after_bits, material);
        let selected = selection_mask(&descriptor);
        let moments = moment_images(&descriptor, variant, &selected);
        before.push(parameter_snapshot(
            &descriptor,
            &before_bits,
            moments.0,
            moments.1,
        ));
        after.push(parameter_snapshot(
            &descriptor,
            &after_bits,
            moments.2,
            moments.3,
        ));
    }
    Ok((before, after))
}

fn moment_images(
    descriptor: &ParameterShapeDescriptor,
    variant: OptimizerVariant,
    selected: &[bool],
) -> (
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
) {
    let q8 = variant == OptimizerVariant::HybridBlockwiseAdamW8Bit
        && descriptor.kind() == ParameterKind::MatrixWeight
        && descriptor.shape().element_count() >= Q8_THRESHOLD;
    if q8 {
        return q8_moment_images(descriptor, selected.iter().any(|value| *value));
    }
    binary32_moment_images(selected)
}

fn binary32_moment_images(
    selected: &[bool],
) -> (
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
) {
    let first_before = vec![0.5_f32.to_bits(); selected.len()];
    let second_before = vec![0.25_f32.to_bits(); selected.len()];
    let first_after = reset_selected(&first_before, selected);
    let second_after = reset_selected(&second_before, selected);
    (
        binary32_moment(&first_before),
        binary32_moment(&second_before),
        binary32_moment(&first_after),
        binary32_moment(&second_after),
    )
}

fn q8_moment_images(
    descriptor: &ParameterShapeDescriptor,
    selected: bool,
) -> (
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
    CompletedResetMomentSnapshot,
) {
    let count = descriptor.shape().element_count() as usize;
    let scales = descriptor.shape().element_count().div_ceil(Q8_BLOCK_SIZE) as usize;
    let first_before = q8_moment(&vec![11; count], &vec![1.0_f32.to_bits(); scales]);
    let second_before = q8_moment(&vec![21; count], &vec![1.5_f32.to_bits(); scales]);
    let first_after = if selected {
        q8_moment(&vec![12; count], &vec![2.0_f32.to_bits(); scales])
    } else {
        first_before.clone()
    };
    let second_after = if selected {
        q8_moment(&vec![22; count], &vec![2.5_f32.to_bits(); scales])
    } else {
        second_before.clone()
    };
    (first_before, second_before, first_after, second_after)
}

fn binary32_moment(bits: &[u32]) -> CompletedResetMomentSnapshot {
    CompletedResetMomentSnapshot::new("binary32", Some(binary32_payload(bits)), None, None)
}

fn q8_moment(codes: &[u8], scales: &[u32]) -> CompletedResetMomentSnapshot {
    CompletedResetMomentSnapshot::new(
        "blockwise_q8",
        None,
        Some(byte_payload(codes)),
        Some(binary32_payload(scales)),
    )
}

fn reset_selected(before: &[u32], selected: &[bool]) -> Vec<u32> {
    before
        .iter()
        .zip(selected)
        .map(|(value, reset)| if *reset { 0 } else { *value })
        .collect()
}

fn parameter_snapshot(
    descriptor: &ParameterShapeDescriptor,
    parameter: &[u32],
    first: CompletedResetMomentSnapshot,
    second: CompletedResetMomentSnapshot,
) -> CompletedResetParameterSnapshot {
    CompletedResetParameterSnapshot::new(
        descriptor.canonical_name(),
        descriptor.shape().dimensions(),
        binary32_payload(parameter),
        first,
        second,
    )
}

fn selection_mask(descriptor: &ParameterShapeDescriptor) -> Vec<bool> {
    let mut selected = vec![false; descriptor.shape().element_count() as usize];
    if descriptor.block_ordinal() != Some(0) {
        return selected;
    }
    match descriptor.graph_role() {
        GraphParameterRole::BlockUpProjectionWeight
        | GraphParameterRole::BlockGateProjectionWeight => {
            let width = descriptor.shape().dimensions()[1] as usize;
            selected[width..2 * width].fill(true);
        }
        GraphParameterRole::BlockDownProjectionWeight => {
            let columns = descriptor.shape().dimensions()[1] as usize;
            for row in 0..descriptor.shape().dimensions()[0] as usize {
                selected[row * columns + INTERMEDIATE_INDEX as usize] = true;
            }
        }
        _ => {}
    }
    selected
}

fn apply_material(
    descriptor: &ParameterShapeDescriptor,
    values: &mut [u32],
    material: &CompletedResetMaterialSlice,
) {
    if descriptor.block_ordinal() != Some(0) {
        return;
    }
    match descriptor.graph_role() {
        GraphParameterRole::BlockUpProjectionWeight => {
            apply_row(descriptor, values, material.up_projection_row().bits());
        }
        GraphParameterRole::BlockGateProjectionWeight => {
            apply_row(descriptor, values, material.gate_projection_row().bits());
        }
        GraphParameterRole::BlockDownProjectionWeight => {
            let columns = descriptor.shape().dimensions()[1] as usize;
            for (row, value) in material.down_projection_column().bits().iter().enumerate() {
                values[row * columns + INTERMEDIATE_INDEX as usize] = *value;
            }
        }
        _ => {}
    }
}

fn apply_row(descriptor: &ParameterShapeDescriptor, values: &mut [u32], material: &[u32]) {
    let width = descriptor.shape().dimensions()[1] as usize;
    values[width..2 * width].copy_from_slice(material);
}

fn cohorts(
    configuration: &AdmittedConfiguration,
) -> (CompletedResetCohortSnapshot, CompletedResetCohortSnapshot) {
    let model = configuration.model_configuration();
    let count = (2 * model.model_width()
        + model.block_count() * (model.model_width() + model.intermediate_width())
        + model.output_width()) as usize;
    let before_bits = vec![0.5_f32.to_bits(); count];
    let mut after_bits = before_bits.clone();
    after_bits[129] = 1.0_f32.to_bits();
    (
        CompletedResetCohortSnapshot::new(
            binary32_payload(&before_bits),
            binary32_payload(&before_bits),
            7,
        ),
        CompletedResetCohortSnapshot::new(
            binary32_payload(&after_bits),
            binary32_payload(&after_bits),
            7,
        ),
    )
}

fn ledger(
    initialization_identity: &str,
    entries: &[CompletedResetLedgerEntrySnapshot],
    bytes: &[u8],
) -> CompletedResetLedgerSnapshot {
    CompletedResetLedgerSnapshot::new(initialization_identity, entries, byte_payload(bytes))
}

fn event(
    configuration: &AdmittedConfiguration,
    initialization_identity: &str,
    material: &CompletedResetMaterialSlice,
    pre_ledger_sha256: &str,
    post_ledger_sha256: &str,
) -> CompletedResetEventSnapshot {
    let optimizer = configuration
        .optimizer_configuration()
        .map(|value| value.optimizer_variant().identifier())
        .unwrap_or("missing");
    CompletedResetEventSnapshot::new(
        CompletedResetEventFields {
            action_identity_sha256: ACTION_IDENTITY.to_owned(),
            initialization_identity_sha256: initialization_identity.to_owned(),
            policy_identity_sha256: Some(POLICY_IDENTITY.to_owned()),
            parameter_seed: "0x0000000000000123".to_owned(),
            optimizer_variant_id: optimizer.to_owned(),
            pre_parameter_generation_id: PRE_GENERATION.to_owned(),
            post_parameter_generation_id: POST_GENERATION.to_owned(),
            pre_ledger_sha256: pre_ledger_sha256.to_owned(),
            post_ledger_sha256: post_ledger_sha256.to_owned(),
        },
        &[material.selection().clone()],
        byte_payload(b"completed-reset-event"),
    )
}

fn state(
    configuration: &AdmittedConfiguration,
    generation: &str,
    optimizer: &str,
    parameters: &[CompletedResetParameterSnapshot],
    cohorts: CompletedResetCohortSnapshot,
    ledger: CompletedResetLedgerSnapshot,
    event: Option<CompletedResetEventSnapshot>,
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        CompletedResetStateFields {
            schema_id: CompletedResetStateSnapshot::SCHEMA_ID.to_owned(),
            configuration_sha256: configuration.configuration_sha256().to_owned(),
            parameter_generation_id: generation.to_owned(),
            optimizer_variant_id: optimizer.to_owned(),
        },
        parameters,
        cohorts,
        ledger,
        event,
    )
}
