//! Complete-graph rust_burn backward ownership, inventory, and physical-storage tests.

use std::{error::Error, io};

use burn::tensor::DType;
use kamerton_configuration::LossIdentity;

use super::when_graph_forward_is_exercised_tests::{configuration_with_loss, shape};
use super::*;

use super::manual_reference as reference;

#[test]
fn should_preserve_prevalidation_authority_then_consume_the_matching_reverse()
-> Result<(), Box<dyn Error>> {
    // Given: two successful forwards make only the later publication current.
    let configuration = configuration_with_loss(true, LossIdentity::MeanSquaredError)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let input_shape = shape([2, 2])?;
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let stale = forward(&mut engine, &input_shape, &input, "batch-old")?;
    let current = forward(&mut engine, &input_shape, &input, "batch-current")?;
    let wrong_shape = shape([2, 1])?;
    let prediction_shape = shape([2, 2])?;
    let class_shape = kamerton_contracts::v1::TensorShape::new(&[2])?;
    let target_values = [0.25_f32, -0.5, 1.5, 0.75];

    // When: stale publication, wrong batch, and malformed target claims precede one valid reverse.
    assert_prevalidation_refusals(
        &mut engine,
        &stale,
        &current,
        &prediction_shape,
        &wrong_shape,
        &class_shape,
        &target_values,
    );
    let observed = backward(
        &mut engine,
        &current,
        &BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &target_values,
        },
        "batch-current",
    )?;
    let reused = backward(
        &mut engine,
        &current,
        &BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &target_values,
        },
        "batch-current",
    );

    // Then: only reverse execution consumes authority and complete output is published exactly once.
    assert!(observed.matches_forward(&current));
    assert!(!observed.matches_forward(&stale));
    assert!(engine.activation_cache().is_none());
    assert!(matches!(
        reused,
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert_complete_result(&engine, &observed, "batch-current")?;
    Ok(())
}

fn assert_prevalidation_refusals(
    engine: &mut InitializedBurnEngine,
    stale: &BurnGraphForwardResult,
    current: &BurnGraphForwardResult,
    prediction_shape: &kamerton_contracts::v1::TensorShape,
    wrong_shape: &kamerton_contracts::v1::TensorShape,
    class_shape: &kamerton_contracts::v1::TensorShape,
    target_values: &[f32],
) {
    let target = BurnGraphTarget::MeanSquaredError {
        shape: prediction_shape,
        values: target_values,
    };
    let stale_result = backward(engine, stale, &target, "batch-old");
    let wrong_batch = backward(engine, current, &target, "batch-other");
    let malformed = backward(
        engine,
        current,
        &BurnGraphTarget::MeanSquaredError {
            shape: wrong_shape,
            values: &[0.0, 1.0],
        },
        "batch-current",
    );
    let wrong_loss = backward(
        engine,
        current,
        &BurnGraphTarget::SoftmaxCrossEntropy {
            shape: class_shape,
            class_index: &[0, 1],
        },
        "batch-current",
    );
    assert!(matches!(
        stale_result,
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(matches!(
        wrong_batch,
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(matches!(
        malformed,
        Err(BurnGraphBackwardError::TargetShapeMismatch { .. })
    ));
    assert!(matches!(
        wrong_loss,
        Err(BurnGraphBackwardError::TargetLossMismatch)
    ));
}

#[rstest::rstest]
#[case::rocm_bf16_unbiased_mse(false, LossIdentity::MeanSquaredError)]
#[case::rocm_bf16_biased_mse(true, LossIdentity::MeanSquaredError)]
#[case::rocm_bf16_unbiased_ce(false, LossIdentity::SoftmaxCrossEntropy)]
#[case::rocm_bf16_biased_ce(true, LossIdentity::SoftmaxCrossEntropy)]
fn should_publish_complete_gradients_when_both_losses_and_output_heads_reverse(
    #[case] output_bias: bool,
    #[case] loss_identity: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: every configured loss/head pair over the same asymmetric two-block graph input.
    let input_shape = shape([2, 2])?;
    let prediction_shape = shape([2, 2])?;
    let class_shape = kamerton_contracts::v1::TensorShape::new(&[2])?;
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let mse_target = [0.25_f32, -0.5, 1.5, 0.75];
    let class_index = [0_u32, 1];
    let configuration = configuration_with_loss(output_bias, loss_identity)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let forward = forward(&mut engine, &input_shape, &input, "batch-gradient")?;
    let target = match loss_identity {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &mse_target,
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &class_index,
        },
    };

    // When: Burn differentiates the configured scalar objective over the retained tape.
    let observed = backward(&mut engine, &forward, &target, "batch-gradient")?;

    // Then: storage and complete canonical inventory match the frozen graph contract.
    assert_complete_result(&engine, &observed, "batch-gradient")?;
    assert!(observed.loss().is_finite());
    assert!(observed.loss() >= 0.0);
    assert_eq!(
        observed
            .gradient_registry()
            .get("output_projection.bias")
            .is_some(),
        output_bias,
    );
    Ok(())
}

#[test]
fn should_match_independent_manual_gradient_when_complete_mse_graph_reverses()
-> Result<(), Box<dyn Error>> {
    // Given: one deterministic two-block graph and a separately expanded manual reverse.
    let configuration = configuration_with_loss(false, LossIdentity::MeanSquaredError)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    // Exact shared-wiring witness; matrix numerical acceptance uses its own calibrated outputs.
    engine.select_exact_wiring_route();
    let input_shape = shape([2, 2])?;
    let prediction_shape = shape([2, 2])?;
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let target = [0.25_f32, -0.5, 1.5, 0.75];
    let expected = reference::evaluate_mse(&engine, &input, &target)?;
    let forward = forward(&mut engine, &input_shape, &input, "batch-manual")?;

    // When: the public operation differentiates the matching retained graph once.
    let observed = backward(
        &mut engine,
        &forward,
        &BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &target,
        },
        "batch-manual",
    )?;

    // Then: every storage boundary and canonical gradient agrees with independent scalar code.
    assert_matches_manual_reference(&observed, &expected);
    Ok(())
}

#[test]
fn should_match_independent_manual_gradient_when_complete_cross_entropy_graph_reverses()
-> Result<(), Box<dyn Error>> {
    // Given: one two-block CE graph and an independently expanded stable-softmax reverse.
    let configuration = configuration_with_loss(false, LossIdentity::SoftmaxCrossEntropy)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    // Exact shared-wiring witness; matrix numerical acceptance uses its own calibrated outputs.
    engine.select_exact_wiring_route();
    let input_shape = shape([2, 2])?;
    let class_shape = kamerton_contracts::v1::TensorShape::new(&[2])?;
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let class_index = [0_u32, 1];
    let expected = reference::evaluate_softmax_cross_entropy(&engine, &input, &class_index)?;
    let forward = forward(&mut engine, &input_shape, &input, "batch-manual-ce")?;

    // When: Burn differentiates the matching retained CE graph once.
    let observed = backward(
        &mut engine,
        &forward,
        &BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &class_index,
        },
        "batch-manual-ce",
    )?;

    // Then: the final BF16 probability gradient and every canonical gradient match the witness.
    assert_matches_manual_reference(&observed, &expected);
    Ok(())
}

#[test]
fn should_consume_cache_without_mutating_parameters_when_finite_target_overflows_squared_loss()
-> Result<(), Box<dyn Error>> {
    // Given: a valid forward and finite BF16-representable targets whose fp32 squares overflow.
    let configuration = configuration_with_loss(false, LossIdentity::MeanSquaredError)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let input_shape = shape([2, 2])?;
    let prediction_shape = shape([2, 2])?;
    let forward = forward(&mut engine, &input_shape, &[0.0; 4], "batch-overflow")?;
    let before_generation = engine.parameter_generation_id().clone();
    let before_parameters = parameter_words(&engine)?;
    let target = [1.0e20_f32; 4];

    // When: the real loss transaction starts, then its fp32 square reaches infinity.
    let observed = backward(
        &mut engine,
        &forward,
        &BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &target,
        },
        "batch-overflow",
    );
    let reused = backward(
        &mut engine,
        &forward,
        &BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &target,
        },
        "batch-overflow",
    );

    // Then: terminal nonfiniteness consumes only the tape and publishes or mutates nothing.
    assert!(matches!(
        observed,
        Err(BurnGraphBackwardError::NonFiniteBoundaryValue { identity, index })
            if identity == "mean_squared_error_loss" && index == 0
    ));
    assert!(matches!(
        reused,
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(engine.activation_cache().is_none());
    assert_eq!(engine.parameter_generation_id(), &before_generation);
    assert_eq!(parameter_words(&engine)?, before_parameters);
    Ok(())
}

use super::manual_reference::assertions::assert_matches_manual_reference;

type ParameterWords = Vec<(String, Vec<u32>)>;

fn parameter_words(engine: &InitializedBurnEngine) -> Result<ParameterWords, Box<dyn Error>> {
    let mut result = Vec::new();
    result.try_reserve_exact(engine.parameter_registry().len())?;
    for parameter in engine.parameter_registry().entries() {
        let data = if let Some(tensor) = parameter.rank_one_tensor() {
            tensor.clone().without_autodiff().into_data()
        } else if let Some(tensor) = parameter.rank_two_tensor() {
            tensor.clone().without_autodiff().into_data()
        } else {
            return Err(io::Error::other("parameter has unsupported rank").into());
        };
        result.push((
            parameter.canonical_name().to_owned(),
            data.as_slice::<f32>()?
                .iter()
                .map(|value| value.to_bits())
                .collect(),
        ));
    }
    Ok(result)
}

fn assert_complete_result(
    engine: &InitializedBurnEngine,
    result: &BurnGraphBackwardResult,
    batch_identity: &str,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(result.input_gradient_shape().dimensions(), &[2, 2]);
    assert_eq!(result.input_gradient_values().len(), 4);
    assert!(
        result
            .input_gradient_values()
            .iter()
            .all(|value| value.is_finite())
    );
    assert_eq!(result.input_gradient_tensor().dtype(), DType::BF16);
    assert_eq!(result.activation_data_type().identifier(), "bf16");
    assert_eq!(result.parameter_gradient_data_type().identifier(), "fp32");
    let gradients = result.gradient_registry();
    assert_eq!(gradients.len(), engine.parameter_registry().len());
    assert!(!gradients.is_empty());
    assert_eq!(
        gradients.source_parameter_generation_id(),
        engine.parameter_generation_id(),
    );
    assert_eq!(
        gradients.configuration_sha256(),
        engine.configuration_sha256()
    );
    assert_eq!(gradients.batch_identity(), batch_identity);
    for (gradient, parameter) in gradients
        .entries()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        assert_eq!(gradient.canonical_name(), parameter.canonical_name());
        assert_eq!(gradient.shape(), parameter.shape());
        assert!(gradient.values().iter().all(|value| value.is_finite()));
        if gradient.tensor().data_type() != DType::F32 {
            return Err(io::Error::other("parameter gradient was not resident fp32").into());
        }
    }
    Ok(())
}
