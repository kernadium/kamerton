//! Exact explicit-checkpoint and adjacent authority-refusal tests.

use std::{error::Error, io};

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerVariant, ParameterKind, ParameterShapeDescriptor,
    ParameterShapePlan,
};
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack, tensorpack_sha256};

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::initialize_rocm_unregistered;
use crate::runner::BurnTrainingError;
use crate::runner::comparison_export::materialize_optimizer_state_tensorpack;

const Q8_THRESHOLD: u64 = 4096;
const FIRST_BETA_PRODUCT: &str = "optimizer_state.first_beta_product";
const SECOND_BETA_PRODUCT: &str = "optimizer_state.second_beta_product";
const UPDATE_COUNT: &str = "optimizer_state.update_count";

#[rstest::rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::q8(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_dump_exact_complete_initial_state_for_both_optimizer_variants(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete freshly initialized rust_burn parameter and optimizer generation.
    let configuration = training_configuration(variant)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let state = crate::test_support::training_state(configuration, engine)?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let expected_state = expected_initial_state_tensorpack(state.configuration(), variant)?;

    // When: the runner explicitly materializes a complete optimizer checkpoint.
    let observed = dump_optimizer_state(&state)?;

    // Then: the independently assembled inventory, descriptor, ledger, and identity are exact.
    assert_eq!(observed.state_tensorpack_bytes(), expected_state);
    assert_eq!(
        observed.neuron_reset_ledger_bytes(),
        state.generation_ledger_payload()
    );
    let state_sha256 = tensorpack_sha256(&expected_state);
    let expected_descriptor = expected_descriptor(
        state.configuration(),
        variant,
        &generation,
        &expected_state,
        &state_sha256,
        state.generation_ledger_payload(),
        state.generation_ledger_sha256(),
    )?;
    assert_eq!(observed.descriptor_bytes(), expected_descriptor.as_bytes());
    assert_eq!(
        observed.descriptor_byte_count(),
        u64::try_from(expected_descriptor.len())?
    );
    assert_eq!(
        observed.descriptor_sha256(),
        sha256_hex(expected_descriptor.as_bytes())
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        0
    );
    assert_eq!(
        state.engine().parameter_generation_id().as_str(),
        generation
    );
    Ok(())
}

#[test]
fn should_refuse_foreign_configuration_before_optimizer_readback() -> Result<(), Box<dyn Error>> {
    // Given: a valid live Adam generation whose retained configuration is made foreign in place.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let generation = state.engine().parameter_generation_id().clone();
    state.configuration = training_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: dump authenticates the runner owner before constructing a checkpoint transaction.
    let observed = dump_optimizer_state(&state);

    // Then: the adjacent authority mismatch refuses with the live generation unchanged.
    assert!(matches!(
        observed,
        Err(BurnOptimizerStateDumpError::Authority(
            BurnTrainingError::ConfigurationMismatch
        ))
    ));
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        generation.as_str()
    );
    Ok(())
}

#[rstest::rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::q8(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_dump_the_exact_nonzero_state_after_training_adoption(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: one complete resident step whose varied graph inputs produce nonzero state.
    let configuration = training_configuration(variant)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let candidate = super::super::when_training_state_is_composed_tests::prepare_candidate(
        &mut state,
        "optimizer-dump-post-apply",
    )?;
    let expected = materialize_optimizer_state_tensorpack(candidate.optimizer_state())?;
    require_nonzero_varied_state(
        &expected.bytes,
        expected.tensor_count,
        expected.payload_byte_count,
    )?;
    let expected_generation = candidate
        .parameter_registry()
        .generation_id()
        .as_str()
        .to_owned();
    state.adopt_training_step(candidate)?;

    // When: the newly adopted optimizer generation is explicitly checkpointed.
    let observed = dump_optimizer_state(&state)?;

    // Then: every named state record is the exact pre-adoption candidate, not stale initial state.
    assert_eq!(observed.state_tensorpack_bytes(), expected.bytes);
    assert_eq!(
        state.engine().parameter_generation_id().as_str(),
        expected_generation
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        1
    );
    Ok(())
}

fn require_nonzero_varied_state(
    bytes: &[u8],
    tensor_count: u32,
    payload_byte_count: u64,
) -> Result<(), Box<dyn Error>> {
    let digest = tensorpack_sha256(bytes);
    let records = decode_tensorpack(
        bytes,
        &digest,
        TensorPackResourceBudget::new(
            u64::try_from(bytes.len())?,
            tensor_count,
            payload_byte_count,
        ),
    )?;
    let mut first_word = None;
    let mut has_nonzero = false;
    let mut has_distinct_words = false;
    for record in records.iter().filter(|record| {
        record.data_type() == ElementDataType::Binary32
            && record.name().as_str().contains("_moment")
    }) {
        for word in record.payload().as_chunks::<4>().0 {
            let word = u32::from_le_bytes(*word);
            has_nonzero |= word & 0x7fff_ffff != 0;
            has_distinct_words |= first_word.is_some_and(|first| first != word);
            first_word.get_or_insert(word);
        }
    }
    if !has_nonzero || !has_distinct_words {
        return Err(io::Error::other("post-apply optimizer state was not varied").into());
    }
    Ok(())
}

fn expected_initial_state_tensorpack(
    configuration: &AdmittedConfiguration,
    variant: OptimizerVariant,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let mut records = Vec::new();
    for index in 0..plan.parameter_count() {
        let parameter = plan.descriptor(index)?;
        append_initial_moment_records(&mut records, variant, &parameter, "first_moment", 127)?;
        append_initial_moment_records(&mut records, variant, &parameter, "second_moment", 0)?;
    }
    let model = configuration.model_configuration();
    let cohort_count = u64::try_from(model.model_width())?
        .checked_mul(2)
        .and_then(|base| {
            u64::try_from(model.model_width())
                .ok()?
                .checked_add(u64::try_from(model.intermediate_width()).ok()?)?
                .checked_mul(u64::try_from(model.block_count()).ok()?)?
                .checked_add(base)
        })
        .and_then(|count| count.checked_add(u64::try_from(model.output_width()).ok()?))
        .ok_or_else(|| io::Error::other("cohort-count overflow"))?;
    records.push(binary32_record(FIRST_BETA_PRODUCT, &[cohort_count], 1.0)?);
    records.push(binary32_record(SECOND_BETA_PRODUCT, &[cohort_count], 1.0)?);
    records.push(TensorRecord::new(
        TensorName::parse(UPDATE_COUNT)?,
        ElementDataType::Unsigned64,
        vec![],
        0_u64.to_le_bytes().to_vec(),
    )?);
    Ok(encode_tensorpack(records)?)
}

fn append_initial_moment_records(
    records: &mut Vec<TensorRecord>,
    variant: OptimizerVariant,
    parameter: &ParameterShapeDescriptor,
    role: &str,
    q8_zero_code: u8,
) -> Result<(), Box<dyn Error>> {
    let name = format!("{}.{role}", parameter.canonical_name());
    if variant == OptimizerVariant::HybridBlockwiseAdamW8Bit
        && parameter.kind() == ParameterKind::MatrixWeight
        && parameter.shape().element_count() >= Q8_THRESHOLD
    {
        records.push(TensorRecord::new(
            TensorName::parse(format!("{name}.moment_code"))?,
            ElementDataType::Unsigned8,
            parameter.shape().dimensions().to_vec(),
            vec![q8_zero_code; usize::try_from(parameter.shape().element_count())?],
        )?);
        let scale_count = parameter.shape().element_count().div_ceil(256);
        records.push(binary32_record(
            &format!("{name}.moment_scale"),
            &[scale_count],
            0.0,
        )?);
    } else {
        records.push(binary32_record(&name, parameter.shape().dimensions(), 0.0)?);
    }
    Ok(())
}

fn binary32_record(
    name: &str,
    dimensions: &[u64],
    value: f32,
) -> Result<TensorRecord, Box<dyn Error>> {
    let element_count = dimensions.iter().try_fold(1_u64, |count, dimension| {
        count
            .checked_mul(*dimension)
            .ok_or_else(|| io::Error::other("element-count overflow"))
    })?;
    let mut payload = Vec::new();
    for _ in 0..element_count {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        dimensions.to_vec(),
        payload,
    )?)
}

fn expected_descriptor(
    configuration: &AdmittedConfiguration,
    variant: OptimizerVariant,
    generation: &str,
    state_bytes: &[u8],
    state_sha256: &str,
    ledger_bytes: &[u8],
    ledger_sha256: &str,
) -> Result<String, Box<dyn Error>> {
    let compatibility = OptimizerStateCompatibility::derive(configuration)?;
    Ok(format!(
        "{{\"configuration_sha256\":\"{}\",\"contract_id\":\"kamerton:optimizer_state:1.0\",\"neuron_reset_generation_ledger\":{{\"byte_count\":\"{}\",\"sha256\":\"{}\"}},\"optimizer_state_compatibility\":{},\"optimizer_state_compatibility_sha256\":\"{}\",\"optimizer_variant\":\"{}\",\"parameter_generation_id\":\"{}\",\"state_tensorpack\":{{\"byte_count\":\"{}\",\"sha256\":\"{}\"}}}}",
        configuration.configuration_sha256(),
        ledger_bytes.len(),
        ledger_sha256,
        String::from_utf8(compatibility.serialize()?)?,
        compatibility.sha256()?,
        variant.identifier(),
        generation,
        state_bytes.len(),
        state_sha256
    ))
}
