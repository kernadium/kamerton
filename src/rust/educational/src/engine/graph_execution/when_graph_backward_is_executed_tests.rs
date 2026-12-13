//! Complete graph-backward behavior, storage, and authority tests.

use std::error::Error;

use super::super::{GraphExecutionError, GraphInputGradient, GraphTarget, backward, forward};
use super::graph_test_support::{binary32, engine, model, unsigned32};
use crate::configuration::{LossIdentity, WorkloadConfiguration};
use crate::kernels::{EducationalExecutionProfile, OperatorError};

fn mse_forward_fixture(
    batch_id: &str,
    profile: EducationalExecutionProfile,
) -> Result<
    (
        super::super::InitializedEngine,
        super::super::GraphForwardResult,
    ),
    Box<dyn Error>,
> {
    let mut engine = engine(model(true, 1, 1.0)?)?;
    let input = binary32(&[2.0_f32], &[1, 1])?;
    let forward_result = forward(
        &mut engine,
        WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?,
        &input.view()?,
        batch_id,
        profile,
    )?;
    Ok((engine, forward_result))
}

#[test]
fn should_publish_complete_canonical_gradients_when_fp32_graph_runs_backward()
-> Result<(), Box<dyn Error>> {
    // Given: One exact fp32 forward authority and a finite MSE target.
    let (mut engine, forward_result) =
        mse_forward_fixture("batch-1", EducationalExecutionProfile::Binary32Diagnostic)?;
    let target = binary32(&[1.5_f32], &[1, 1])?;

    // When: Backward consumes the matching authority exactly once.
    let result = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(target.view()?),
        "batch-1",
    )?;

    // Then: Every master parameter has one finite fp32 gradient in canonical order.
    let registry = result.gradient_registry();
    assert_eq!(registry.len(), engine.parameter_registry().len());
    assert_eq!(
        registry.source_parameter_generation_id(),
        engine.parameter_generation_id()
    );
    for (gradient, parameter) in registry
        .entries()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        assert_eq!(gradient.canonical_name(), parameter.canonical_name());
        assert_eq!(gradient.tensor().shape(), parameter.shape());
        assert!(
            gradient
                .tensor()
                .values()
                .iter()
                .all(|value| value.is_finite())
        );
    }
    assert!(matches!(
        result.input_gradient(),
        GraphInputGradient::Binary32(_)
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_keep_parameter_gradients_fp32_when_bfloat16_graph_runs_backward()
-> Result<(), Box<dyn Error>> {
    // Given: One bfloat16 forward authority and a finite fp32 MSE target.
    let (mut engine, forward_result) =
        mse_forward_fixture("batch-2", EducationalExecutionProfile::BFloat16Conformance)?;
    let target = binary32(&[1.5_f32], &[1, 1])?;

    // When: Reverse evaluation crosses every declared bfloat16 activation store.
    let result = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(target.view()?),
        "batch-2",
    )?;

    // Then: The input gradient is bfloat16 while every parameter gradient remains fp32.
    assert!(matches!(
        result.input_gradient(),
        GraphInputGradient::BFloat16(_)
    ));
    assert!(result.loss().values()[0].is_finite());
    assert!(
        result
            .gradient_registry()
            .entries()
            .iter()
            .flat_map(|entry| entry.tensor().values())
            .all(|value| value.is_finite())
    );
    Ok(())
}

#[test]
fn should_omit_bias_gradient_when_softmax_graph_is_bias_free() -> Result<(), Box<dyn Error>> {
    // Given: A two-class graph with equal output weights and no output bias parameter.
    let mut engine = engine(model(false, 2, 1.0)?)?;
    let input = binary32(&[2.0_f32], &[1, 1])?;
    let forward_result = forward(
        &mut engine,
        WorkloadConfiguration::new(1, Some(LossIdentity::SoftmaxCrossEntropy))?,
        &input.view()?,
        "batch-3",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let target = unsigned32(&[1_u32], &[1])?;

    // When: Backward evaluates class-index cross entropy and the bias-free head.
    let result = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::SoftmaxCrossEntropy(target.view()?),
        "batch-3",
    )?;

    // Then: Equal logits yield ln(2) and the conditional bias gradient is absent.
    assert_eq!(result.loss().values()[0].to_bits(), 2.0_f32.ln().to_bits());
    assert!(
        result
            .gradient_registry()
            .get("output_projection.bias")
            .is_none()
    );
    assert_eq!(
        result.gradient_registry().len(),
        engine.parameter_registry().len()
    );
    Ok(())
}

#[test]
fn should_preserve_then_consume_authority_when_backward_claims_are_checked()
-> Result<(), Box<dyn Error>> {
    // Given: One fp32 forward result, a malformed target, and a matching target.
    let (mut engine, forward_result) =
        mse_forward_fixture("batch-4", EducationalExecutionProfile::Binary32Diagnostic)?;
    let malformed_target = binary32(&[0.0_f32, 1.0_f32], &[1, 2])?;
    let matching_target = binary32(&[1.5_f32], &[1, 1])?;

    // When: Structural and batch claims fail before one matching call consumes authority.
    let malformed = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(malformed_target.view()?),
        "batch-4",
    );
    let wrong_batch = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(matching_target.view()?),
        "batch-other",
    );
    let matching = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(matching_target.view()?),
        "batch-4",
    );
    let reused = backward(
        &mut engine,
        &forward_result,
        &GraphTarget::MeanSquaredError(matching_target.view()?),
        "batch-4",
    );

    // Then: Preflight refusals preserve authority, success consumes it, and reuse is stale.
    assert!(matches!(
        malformed,
        Err(GraphExecutionError::Operator(OperatorError::ShapeMismatch))
    ));
    assert!(matches!(
        wrong_batch,
        Err(GraphExecutionError::Operator(
            OperatorError::StaleOrMissingCache
        ))
    ));
    assert!(matching.is_ok());
    assert!(matches!(
        reused,
        Err(GraphExecutionError::Operator(
            OperatorError::StaleOrMissingCache
        ))
    ));
    Ok(())
}
