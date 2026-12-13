//! Actual native graph answers, typed storage, and output-ownership controls.

use super::test_support::{Fixture, assert_backward_bits, engine};
use super::{ComputeProfile, EngineError, Target};
use rstest::rstest;
use std::error::Error;

#[test]
fn should_refuse_shape_and_execution_when_actual_native_inputs_are_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: the actual tiny engine and an independently malformed worker proposal.
    let mut ordinary = engine(Fixture::tiny(ComputeProfile::Binary32)?)?;
    let mut no_workers = Fixture::tiny(ComputeProfile::Binary32)?;
    no_workers.workers = 0;
    // When: actual graph admission receives the malformed extent, workload or worker geometry.
    // Then: codec extent, workload shape and worker refusals keep their exact layers.
    assert!(matches!(
        ordinary.forward(vec![0.0; 3], 2, "bad_extent"),
        Err(EngineError::TensorPack(
            kamerton_tensorpack::TensorPackError::PayloadByteCountMismatch {
                expected: 16,
                actual: 12
            }
        ))
    ));
    assert!(matches!(
        ordinary.forward(vec![0.0; 6], 3, "bad_workload"),
        Err(EngineError::Shape)
    ));
    assert!(ordinary.forward_state().is_none());
    assert!(matches!(engine(no_workers), Err(EngineError::Execution)));
    Ok(())
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_attest_ascending_portable_routes_and_preserve_partition_bits(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: real nonzero portable weights and a batch with row tails.
    let batch = 31;
    let source = |workers| {
        let mut fixture = Fixture::tiny(profile)?;
        fixture.matrix_value = 0.125;
        fixture.workers = workers;
        fixture.batch = Some(batch);
        engine(fixture)
    };
    let mut serial = source(1)?;
    let mut parallel = source(2)?;
    // When: actual portable projections execute, then full backward consumes their authority.
    let input: Vec<_> = [0.25, -0.5, 0.75, 1.0]
        .into_iter()
        .cycle()
        .take(batch * 2)
        .collect();
    let target = vec![0.0; batch * 2];
    let left = serial.forward(input.clone(), batch, "threshold")?;
    assert_eq!(
        left.projection_contraction_route(),
        crate::engine::ProjectionContractionRoute::AscendingK
    );
    let bytes = left.output().record("output")?;
    assert_eq!(
        bytes,
        parallel
            .forward(input, batch, "threshold")?
            .output()
            .record("output")?
    );
    assert!(bytes.payload().iter().any(|byte| *byte != 0));
    let first = serial.backward(Target::MeanSquaredError(&target), "threshold")?;
    let second = parallel.backward(Target::MeanSquaredError(&target), "threshold")?;
    // Then: exact within-route output/gradient identity, with no sequential-K substitution claim.
    assert_eq!(first.gradients().dump()?, second.gradients().dump()?);
    Ok(())
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16, 2)]
#[case::fp32(ComputeProfile::Binary32, 4)]
fn should_retain_real_compute_width_and_exact_bias_loss_when_graph_is_executed(
    #[case] profile: ComputeProfile,
    #[case] element_bytes: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: zero matrix weights, unit normalization scales, and exact half biases.
    let mut engine = engine(Fixture::tiny(profile)?)?;

    // When: complete forward and MSE backward execute over an authenticated configuration.
    let forward = engine.forward(vec![0.0; 4], 2, "bias_batch")?;
    assert_eq!(forward.output().byte_count(), 4 * element_bytes);
    assert_eq!(forward.output().value(0, 0), Some(0.5));
    let backward = engine.backward(Target::MeanSquaredError(&[0.25; 4]), "bias_batch")?;

    // Then: the exact loss, bias gradient, and zero graph derivatives match hand arithmetic.
    assert_eq!(backward.loss().to_bits(), 0.0625_f32.to_bits());
    assert_eq!(backward.input_gradient().value(0, 0), Some(0.0));
    let last = backward.gradients.values.len() - 1;
    assert_eq!(
        backward.gradients.values(last),
        Some([0.25_f32; 2].as_slice())
    );
    assert!(
        backward.gradients.values[..last]
            .iter()
            .flatten()
            .all(|value| *value == 0.0)
    );
    assert!(engine.forward_state().is_none());
    Ok(())
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_match_equal_logit_class_derivatives_when_cross_entropy_is_executed(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: exact equal logits in the configured class-index loss route.
    let mut fixture = Fixture::tiny(profile)?;
    fixture.loss = kamerton_configuration::LossIdentity::SoftmaxCrossEntropy;
    let mut engine = engine(fixture)?;
    engine.forward(vec![0.0; 4], 2, "class_batch")?;

    // When: native backward consumes both identical class targets.
    let result = engine.backward(Target::SoftmaxCrossEntropy(&[0, 0]), "class_batch")?;

    // Then: class probabilities yield exact half bias derivatives in canonical order.
    let last = result.gradients.values.len() - 1;
    assert_eq!(
        result.gradients.values(last),
        Some([-0.5_f32, 0.5].as_slice())
    );
    assert_eq!(result.loss().to_bits(), 2.0_f32.ln().to_bits());
    Ok(())
}

#[test]
fn should_refuse_wrong_target_without_consuming_authority_when_backward_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: an MSE-configured forward with current native activation authority.
    let mut engine = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    engine.forward(vec![0.0; 4], 2, "batch")?;
    let cache = engine.dump_cache()?;

    // When: a class target is supplied to the wrong configured loss.
    let result = engine.backward(Target::SoftmaxCrossEntropy(&[0, 0]), "batch");

    // Then: the typed refusal preserves every retained cache byte.
    assert!(matches!(result, Err(EngineError::Target)));
    assert_eq!(engine.dump_cache()?, cache);
    Ok(())
}

#[test]
fn should_refuse_wrong_batch_and_double_use_when_backward_authority_is_consumed()
-> Result<(), Box<dyn Error>> {
    // Given: one complete current forward.
    let mut engine = engine(Fixture::tiny(ComputeProfile::Binary32)?)?;
    engine.forward(vec![0.0; 4], 2, "original")?;

    // When: foreign-batch and repeated-consumption requests are made.
    let foreign = engine.backward(Target::MeanSquaredError(&[0.0; 4]), "foreign");
    assert!(matches!(foreign, Err(EngineError::Authority)));
    let _ = engine.backward(Target::MeanSquaredError(&[0.0; 4]), "original")?;
    let repeated = engine.backward(Target::MeanSquaredError(&[0.0; 4]), "original");

    // Then: only the original first backward succeeds.
    assert!(matches!(repeated, Err(EngineError::ForwardState)));
    Ok(())
}

// Each extra worker needs MINIMUM_WORK_PER_WORKER = 2^15 scalar operations of work.
// Width 32, batch 64: the matrix products are split; the column sums (2048 work) are not.
// Width 4, outputs 9, batch 16384: the output-bias sums (147456 work) afford four workers
// and the RMSNorm gain sums (65536 work) two, so both kinds of column sum are split.
#[rstest]
#[case::bf16_matrix_two(ComputeProfile::BFloat16, 32, 32, 64, 2)]
#[case::fp32_matrix_two(ComputeProfile::Binary32, 32, 32, 64, 2)]
#[case::bf16_column_sums_two(ComputeProfile::BFloat16, 4, 9, 16_384, 2)]
#[case::bf16_column_sums_four(ComputeProfile::BFloat16, 4, 9, 16_384, 4)]
#[case::fp32_column_sums_two(ComputeProfile::Binary32, 4, 9, 16_384, 2)]
#[case::fp32_column_sums_four(ComputeProfile::Binary32, 4, 9, 16_384, 4)]
fn should_preserve_every_output_bit_when_worker_ownership_changes(
    #[case] profile: ComputeProfile,
    #[case] model_width: i32,
    #[case] output_width: i32,
    #[case] batch: usize,
    #[case] workers: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: one-worker and many-worker engines over the same nonzero graph and batch.
    let model = kamerton_configuration::test_support::model_configuration(
        model_width,
        model_width,
        2 * model_width,
        1,
        output_width,
        true,
    )?;
    let fixture = |workers| {
        let mut fixture = Fixture::tiny(profile)?;
        fixture.model = model;
        fixture.batch = Some(batch);
        fixture.workers = workers;
        fixture.matrix_value = 1.0 / (2 * model_width) as f32;
        fixture.varied_parameters = true;
        Ok::<_, EngineError>(fixture)
    };
    let mut serial = engine(fixture(1)?)?;
    let mut partitioned = engine(fixture(workers)?)?;
    // Neither width is a multiple of five, so a five-value cycle makes neighbouring rows differ.
    let input: Vec<f32> = [0.25, -0.5, 0.75, 1.0, -1.25]
        .into_iter()
        .cycle()
        .take(batch * model_width as usize)
        .collect();
    // Target magnitudes from 1/64 to 1536 make the output-gradient column sums round, so a
    // worker-dependent summation order changes their bits in both compute profiles.
    let target: Vec<f32> = [0.0, 384.0, -0.015625, 5.0, -96.0, 0.75, 1536.0]
        .into_iter()
        .cycle()
        .take(batch * output_width as usize)
        .collect();

    // When: native forward and backward execute with different worker ownership.
    let expected = serial
        .forward(input.clone(), batch, "same")?
        .output()
        .record("output")?;
    let actual = partitioned
        .forward(input, batch, "same")?
        .output()
        .record("output")?;
    let expected_backward = serial.backward(Target::MeanSquaredError(&target), "same")?;
    let actual_backward = partitioned.backward(Target::MeanSquaredError(&target), "same")?;

    // Then: predictions, loss, input gradients and master gradients are bit-identical.
    assert_eq!(expected, actual);
    assert_backward_bits(&expected_backward, &actual_backward)?;
    Ok(())
}
