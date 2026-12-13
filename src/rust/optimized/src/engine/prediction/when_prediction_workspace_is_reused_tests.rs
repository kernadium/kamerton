//! Independent exact answers, scratch custody and failure-atomic caller destinations.

use super::super::test_support::{Fixture, engine, portable_engine};
use super::when_resident_prediction_is_executed_tests::prediction_engine_from_fixture;
use super::*;
use crate::engine::ComputeProfile;
use kamerton_configuration::{ModelConfiguration, ModelConfigurationValues, ParameterShapePlan};
use kamerton_host_parameters::{ParameterRegistry, ParameterRegistryEntry};
use rstest::rstest;
use std::error::Error;

fn identity_model(profile: ComputeProfile, batch: usize) -> Result<Engine, Box<dyn Error>> {
    let mut fixture = Fixture::tiny(profile)?;
    fixture.model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 17,
        model_width: 17,
        intermediate_width: 19,
        block_count: 2,
        output_width: 17,
        output_bias: true,
        rms_epsilon: 3.0,
    })?;
    fixture.batch = Some(batch);
    let source = prediction_engine_from_fixture(fixture)?;
    let model = source.model();
    let plan = ParameterShapePlan::new(&model);
    let mut entries = Vec::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let mut values = vec![0.0; descriptor.shape().element_count() as usize];
        match index {
            // Identity input/head projections; zero down projections leave residuals unchanged.
            0 | 10 => {
                for diagonal in 0..17 {
                    values[diagonal * 17 + diagonal] = 1.0;
                }
            }
            1 | 5 | 9 => values.fill(1.0),
            2 | 3 | 6 | 7 => values.fill(0.125),
            11 => values.fill(0.5),
            _ => {}
        }
        entries.push(ParameterRegistryEntry::new(descriptor, values)?);
    }
    let parameters =
        super::super::Parameters::from_registry(model, ParameterRegistry::new(entries))?;
    Ok(portable_engine(parameters, source.configuration, 1)?)
}

#[rstest]
#[case::bf16_narrow(ComputeProfile::BFloat16, 31)]
#[case::fp32_narrow(ComputeProfile::Binary32, 31)]
#[case::bf16_ascending(ComputeProfile::BFloat16, 32)]
#[case::fp32_ascending(ComputeProfile::Binary32, 32)]
fn should_preserve_independent_exact_answers_and_storage_when_tail_inputs_cycle(
    #[case] profile: ComputeProfile,
    #[case] batch: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: signed unit residuals, epsilon3, identity head and half bias give exact0/1 outputs.
    let mut owner = ResidentPredictionOwner::new(identity_model(profile, batch)?)?;
    let mut independent = ResidentPredictionOwner::new(identity_model(profile, batch)?)?;
    let input: Vec<_> = (0..batch * 17)
        .map(|index| if index % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let flipped: Vec<_> = input.iter().map(|value| -*value).collect();
    let expected: Vec<_> = input.iter().map(|value| value * 0.5 + 0.5).collect();
    let bound = [
        owner.bind_input(input.clone(), batch)?,
        owner.bind_input(flipped, batch)?,
    ];
    let independent_input = independent.bind_input(input, batch)?;
    let old_output = independent.predict(&independent_input)?;
    let old_record = old_output.record("output")?;
    let mut destination = owner.allocate_output()?;
    let destination_backing = destination.backing_store();
    let scratch_backing = owner.workspace.backing_stores();
    // When: both route associations execute every projection on repeated, distinct inputs.
    for ordinal in 0..4 {
        owner.predict_into(&bound[ordinal % 2], &mut destination)?;
        // Then: independent algebra pins every output, not only parity with another engine path.
        for (index, value) in expected.iter().enumerate() {
            let expected = if ordinal % 2 == 0 {
                *value
            } else {
                1.0 - value
            };
            assert_eq!(
                destination.value(index / 17, index % 17).map(f32::to_bits),
                Some(expected.to_bits())
            );
        }
        assert_eq!(destination.backing_store(), destination_backing);
        assert_eq!(owner.workspace.backing_stores(), scratch_backing);
        assert_eq!(owner.completed_forward_count(), ordinal as u64 + 1);
        assert!(owner.engine.forward_state().is_none());
        assert_eq!(old_output.record("output")?, old_record);
    }
    assert_eq!(
        owner.completed_products.load(Ordering::Relaxed),
        4 * (2 + 3 * 2)
    );
    assert_eq!(independent.completed_forward_count(), 1);
    Ok(())
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_match_nonuniform_ordinary_graphs_without_consuming_training_caches(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: nonuniform two-block weights and tails, with separately owning training authority.
    let fixture = || {
        let mut fixture = Fixture::tiny(profile)?;
        fixture.model =
            kamerton_configuration::test_support::model_configuration(17, 19, 35, 2, 17, true)?;
        fixture.batch = Some(3);
        fixture.matrix_value = 1.0 / 64.0;
        fixture.varied_parameters = true;
        Ok::<_, EngineError>(fixture)
    };
    let mut training = engine(fixture()?)?;
    let mut owner = ResidentPredictionOwner::new(prediction_engine_from_fixture(fixture()?)?)?;
    let input: Vec<_> = (0..51)
        .map(|index| (index as f32 % 13.0 - 6.0) / 16.0)
        .collect();
    let expected = training
        .forward(input.clone(), 3, "retained")?
        .output()
        .record("output")?;
    let cache = training.dump_cache()?;
    let bound = owner.bind_input(input, 3)?;
    let mut destination = owner.allocate_output()?;
    // When: private prediction reuses scratch while the independent graph retains backward inputs.
    for _ in 0..3 {
        owner.predict_into(&bound, &mut destination)?;
    }
    // Then: every stored output matches and training cache/one-use backward remains usable.
    assert_eq!(destination.record("output")?, expected);
    assert_eq!(training.dump_cache()?, cache);
    training.backward(
        super::super::Target::MeanSquaredError(&[0.25; 51]),
        "retained",
    )?;
    assert!(training.forward_state().is_none());
    Ok(())
}

#[test]
fn should_preserve_public_output_and_recover_when_private_numerical_work_fails()
-> Result<(), Box<dyn Error>> {
    // Given: one nonzero FP32 graph and an independently retained successful result.
    let mut owner = ResidentPredictionOwner::new(prediction_engine_from_fixture({
        let mut fixture = Fixture::tiny(ComputeProfile::Binary32)?;
        fixture.matrix_value = 0.125;
        fixture
    })?)?;
    let ordinary = owner.bind_input(vec![0.25; 4], 2)?;
    let overflow = owner.bind_input(vec![f32::MAX; 4], 2)?;
    let old_output = owner.predict(&ordinary)?;
    let old_record = old_output.record("output")?;
    let mut destination = owner.allocate_output()?;
    owner.predict_into(&ordinary, &mut destination)?;
    let previous = destination.record("output")?;
    let backing = owner.workspace.backing_stores();
    // When: finite input produces an overflowing RMS statistic after private projections write.
    assert!(matches!(
        owner.predict_into(&overflow, &mut destination),
        Err(EngineError::NonFinite)
    ));
    // Then: caller bytes/count survive; the next call freshly overwrites all dirty scratch.
    assert_eq!(destination.record("output")?, previous);
    assert_eq!(owner.completed_forward_count(), 2);
    owner.predict_into(&ordinary, &mut destination)?;
    assert_eq!(destination.record("output")?, old_record);
    assert_eq!(old_output.record("output")?, old_record);
    assert_eq!(owner.workspace.backing_stores(), backing);
    assert_eq!(owner.completed_forward_count(), 3);
    Ok(())
}

#[test]
fn should_refuse_destination_and_count_boundaries_without_publishing_candidate_bytes()
-> Result<(), Box<dyn Error>> {
    let mut owner = ResidentPredictionOwner::new(identity_model(ComputeProfile::Binary32, 2)?)?;
    let input = owner.bind_input(vec![1.0; 34], 2)?;
    // Given: wrong shape and wrong storage destinations, before any actual matrix work.
    for mut destination in [
        LogicalTensor::zeros(1, 17, ComputeProfile::Binary32)?,
        LogicalTensor::zeros(2, 17, ComputeProfile::BFloat16)?,
    ] {
        let before = destination.record("output")?;
        assert!(matches!(
            owner.predict_into(&input, &mut destination),
            Err(EngineError::Shape)
        ));
        assert_eq!(destination.record("output")?, before);
    }
    assert_eq!(owner.completed_products.load(Ordering::Relaxed), 0);
    // When: actual graph work completes but the public completed count cannot advance.
    let mut destination = owner.allocate_output()?;
    let before = destination.record("output")?;
    owner.completed_forwards = u64::MAX;
    assert!(matches!(
        owner.predict_into(&input, &mut destination),
        Err(EngineError::ExecutionInvariant)
    ));
    // Then: the destination remains unchanged even though the private candidate completed.
    assert_eq!(destination.record("output")?, before);
    assert_eq!(owner.completed_forward_count(), u64::MAX);
    Ok(())
}

#[test]
fn should_round_reusable_bfloat16_stores_once_and_refuse_unrepresentable_buffers()
-> Result<(), Box<dyn Error>> {
    // Given: even/odd BF16 ties, signed zero and a subnormal on the existing producing-store law.
    let mut destination = LogicalTensor::zeros(1, 5, ComputeProfile::BFloat16)?;
    // When: storing values into a reusable logical BF16 destination tensor.
    destination.store_values(
        &[
            1.0 + 1.0 / 256.0,
            1.0 + 3.0 / 256.0,
            -0.0,
            f32::from_bits(0x0001_0000),
            f32::from_bits(1),
        ],
        false,
    )?;
    // Then: exact rounded bytes are produced and unrepresentable buffer shapes are refused.
    let expected: Vec<_> = [0x3f80_u16, 0x3f82, 0x8000, 0x0001, 0x0000]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(destination.record("output")?.payload(), expected);
    assert!(matches!(
        LogicalTensor::zeros(usize::MAX, 2, ComputeProfile::BFloat16),
        Err(EngineError::Shape)
    ));
    assert!(matches!(
        super::super::logical_tensor::allocate_values(usize::MAX, 0.0_f32),
        Err(EngineError::Shape)
    ));
    Ok(())
}
