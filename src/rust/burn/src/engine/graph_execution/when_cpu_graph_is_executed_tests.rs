//! Explicit CPU witnesses for the same graph, store boundaries and one-use reverse authority.

use super::*;
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use rstest::rstest;
use std::error::Error;

pub(crate) use crate::process::execution::admitted_cpu_execution as execution;

pub(super) fn configuration(
    dtype: &str,
    bias: bool,
    loss: LossIdentity,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    crate::test_support::with_execution(
        crate::test_support::configuration_with_loss(bias, loss)?,
        &execution(dtype),
    )
}

#[rstest]
#[case::bf16_unbiased_mse("bf16", false, LossIdentity::MeanSquaredError)]
#[case::bf16_biased_mse("bf16", true, LossIdentity::MeanSquaredError)]
#[case::bf16_unbiased_ce("bf16", false, LossIdentity::SoftmaxCrossEntropy)]
#[case::bf16_biased_ce("bf16", true, LossIdentity::SoftmaxCrossEntropy)]
#[case::fp32_unbiased_mse("fp32", false, LossIdentity::MeanSquaredError)]
#[case::fp32_biased_mse("fp32", true, LossIdentity::MeanSquaredError)]
#[case::fp32_unbiased_ce("fp32", false, LossIdentity::SoftmaxCrossEntropy)]
#[case::fp32_biased_ce("fp32", true, LossIdentity::SoftmaxCrossEntropy)]
fn should_execute_one_cpu_model_for_both_stores_heads_and_losses(
    #[case] dtype: &str,
    #[case] bias: bool,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: explicit Flex FP32/BF16 routes over both head choices and mandatory losses.
    let configuration = configuration(dtype, bias, loss)?;
    let mut engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    let input_shape = TensorShape::new(&[2, 2])?;
    let target_shape = TensorShape::new(&[2])?;
    let target = match loss {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &input_shape,
            values: &[0.125, -0.5, 1.0, 0.25],
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &target_shape,
            class_index: &[1, 0],
        },
    };
    // When: the shared model executes and consumes its actual retained reverse graph.
    let prediction = forward(
        &mut engine,
        &input_shape,
        &[1.0, -2.0, 3.0, 0.5],
        "cpu-batch",
    )?;
    let reverse = backward(&mut engine, &prediction, &target, "cpu-batch")?;
    // Then: finite complete gradients and declared stores accompany consumed authority.
    let expected_dtype = if dtype == "bf16" {
        ElementDataType::BFloat16
    } else {
        ElementDataType::Binary32
    };
    assert_eq!(prediction.activation_data_type(), expected_dtype);
    assert_eq!(reverse.activation_data_type(), expected_dtype);
    assert_eq!(
        reverse.input_gradient_tensor().dtype(),
        burn::tensor::DType::from(engine.compute_dtype())
    );
    assert_eq!(
        reverse.parameter_gradient_data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(
        reverse.gradient_registry().len(),
        engine.parameter_registry().len()
    );
    assert!(reverse.loss().is_finite());
    assert!(
        reverse
            .input_gradient_values()
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(engine.activation_cache().is_none());
    assert!(backward(&mut engine, &prediction, &target, "cpu-batch").is_err());
    Ok(())
}

#[rstest]
#[case::bf16_unbiased_mse("bf16", false, LossIdentity::MeanSquaredError)]
#[case::bf16_biased_mse("bf16", true, LossIdentity::MeanSquaredError)]
#[case::bf16_unbiased_ce("bf16", false, LossIdentity::SoftmaxCrossEntropy)]
#[case::bf16_biased_ce("bf16", true, LossIdentity::SoftmaxCrossEntropy)]
fn should_match_the_preserved_independent_complete_manual_reverse_on_cpu(
    #[case] dtype: &str,
    #[case] bias: bool,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: the same independent scalar two-block reference used by the GPU checks.
    let input_shape = TensorShape::new(&[2, 2])?;
    let class_shape = TensorShape::new(&[2])?;
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let mse = [0.25_f32, -0.5, 1.5, 0.75];
    let classes = [0_u32, 1];
    let configuration = configuration(dtype, bias, loss)?;
    let mut engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    let (expected, target) = match loss {
        LossIdentity::MeanSquaredError => (
            manual_reference::evaluate_mse(&engine, &input, &mse)?,
            BurnGraphTarget::MeanSquaredError {
                shape: &input_shape,
                values: &mse,
            },
        ),
        LossIdentity::SoftmaxCrossEntropy => (
            manual_reference::evaluate_softmax_cross_entropy(&engine, &input, &classes)?,
            BurnGraphTarget::SoftmaxCrossEntropy {
                shape: &class_shape,
                class_index: &classes,
            },
        ),
    };
    // When: the shared production model executes its retained reverse on explicit Flex.
    let prediction = forward(&mut engine, &input_shape, &input, "cpu-manual")?;
    let reverse = backward(&mut engine, &prediction, &target, "cpu-manual")?;
    // Then: every canonical gradient passes the original exact/floor comparisons unchanged.
    manual_reference::assertions::assert_binary32_bits(
        prediction.output_values(),
        &expected.prediction,
    );
    manual_reference::assertions::assert_matches_manual_reference(&reverse, &expected);
    Ok(())
}

#[rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_restore_cpu_cached_outputs_without_replaying_forward(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: both explicit CPU stores and a complete configured producer graph.
    let configuration = configuration(dtype, true, LossIdentity::MeanSquaredError)?;
    let mut engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    let shape = TensorShape::new(&[2, 2])?;
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.125, -0.5, 1.0, 0.25],
    };
    let producer =
        forward_with_cache_retention(&mut engine, &shape, &[1.0, -2.0, 3.0, 0.5], "cpu-cache")?;
    let records = export_activation_cache(&engine, &producer)?;
    let mode = records
        .iter()
        .find(|row| row.name().as_str() == "metadata.numeric_mode")
        .ok_or("numeric mode absent")?;
    assert_eq!(mode.payload(), dtype.as_bytes());
    let transfers = crate::transfer_observation::take();
    assert!(transfers.predictions > 0);
    let live = backward(&mut engine, &producer, &target, "cpu-cache")?;
    // When: genuine cached-output adjoints rebuild authority from the authenticated inventory.
    let (restored, batch) = restore_activation_cache(&mut engine, records)?;
    let cached = backward(&mut engine, &restored, &target, &batch)?;
    // Then: all values and gradients are identical, but the original receipt is not reusable.
    assert_eq!(producer.output_values(), restored.output_values());
    assert_eq!(live.loss().to_bits(), cached.loss().to_bits());
    assert_eq!(live.input_gradient_values(), cached.input_gradient_values());
    for (expected, actual) in live
        .gradient_registry()
        .entries()
        .iter()
        .zip(cached.gradient_registry().entries())
    {
        assert_eq!(expected.canonical_name(), actual.canonical_name());
        assert_eq!(expected.values(), actual.values());
    }
    assert!(backward(&mut engine, &producer, &target, "cpu-cache").is_err());
    Ok(())
}

#[test]
fn should_refuse_fp32_at_named_bf16_segment_boundaries() -> Result<(), Box<dyn Error>> {
    // Given: the admitted FP32 CPU model, not a BF16 configuration relabelled after work.
    let configuration = configuration("fp32", false, LossIdentity::MeanSquaredError)?;
    let engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    // When: a caller selects the explicitly BF16-only lower-level segment API.
    let rms =
        execute_first_block_rms_norm_bf16_training_unregistered(&engine, &[1.0; 4], &[1.0; 4]);
    let projections = execute_first_block_projections_bf16_training_unregistered(
        &engine, &[1.0; 4], &[1.0; 4], &[1.0; 4],
    );
    // Then: a typed dtype refusal precedes creation of any BF16 intermediate.
    assert!(matches!(
        rms,
        Err(BurnRmsNormTrainingError::ExecutionDataTypeMismatch { .. })
    ));
    assert!(matches!(
        projections,
        Err(BurnProjectionTrainingError::RmsNormPrerequisite {
            source: BurnRmsNormTrainingError::ExecutionDataTypeMismatch { .. }
        })
    ));
    Ok(())
}

#[test]
fn should_refuse_foreign_runtime_identity_before_cpu_graph_work() -> Result<(), Box<dyn Error>> {
    // Given: a CPU owner whose source configuration still names the GPU backend.
    let foreign =
        crate::test_support::configuration_with_loss(false, LossIdentity::MeanSquaredError)?;
    let mut engine =
        initialize_cpu_unregistered(&foreign, &crate::test_support::initialization_input(0)?)?;
    let shape = TensorShape::new(&[2, 2])?;
    // When: graph execution requests that mismatched runtime/configuration pair.
    let result = forward(&mut engine, &shape, &[1.0; 4], "cpu-refusal");
    // Then: an explicit route refusal occurs before creating any forward authority.
    assert!(matches!(
        result,
        Err(BurnGraphForwardError::ExecutionPrerequisite {
            source: BurnRmsNormTrainingError::WrongRuntimeRoute
        })
    ));
    assert!(engine.activation_cache().is_none());
    assert!(crate::backend_adapter::BurnOptimizerContext::new(&engine).is_err());
    Ok(())
}

#[test]
fn should_execute_cpu_capability_witnesses_without_inventing_gpu_properties()
-> Result<(), Box<dyn Error>> {
    // Given: an explicitly selected Burn CPU backend, not a GPU availability fallback.
    let observation = query_capability_evidence_for_backend("burn_flex")?;
    // When: validate its actual primitive observations against the independent witness roster.
    capability_observation::validate(&observation)?;
    // Then: both library dtypes are witnessed, while unknown hardware facts remain unclaimed.
    assert_eq!(
        capability_observation::dtype_values(&observation),
        [[
            kamerton_contracts::v1::CapabilityAnswer::Proven(true),
            kamerton_contracts::v1::CapabilityAnswer::Proven(true),
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed
        ]; 2]
    );
    assert_eq!(observation.backend_id, "burn_flex");
    assert_eq!(observation.compute_units, None);
    assert_eq!(observation.shared_memory_bytes, 0);
    assert_eq!(observation.plane_width, (0, 0));
    assert!(query_capability_evidence_for_backend("libtorch").is_err());
    Ok(())
}
