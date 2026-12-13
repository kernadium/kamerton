//! Whole-graph backward KATs through the available physical CubeCL CPU runtime.

use std::error::Error;

use kamerton_configuration::LossIdentity;
use kamerton_contracts::v1::TensorShape;

use super::test_support::{
    configuration, configuration_with_loss, constant_engine, constant_engine_with_delta,
    fixed_engine,
};
use super::{CubeClGraphBackwardError, CubeClGraphTarget, backward, forward};
use crate::{CubeClGraphError, CubeClGraphStage};

#[test]
fn should_match_exact_mse_bits_when_biased_zero_model_runs_backward() -> Result<(), Box<dyn Error>>
{
    // Given: a zero-matrix graph whose sole nonzero output is the exact one-half bias.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.0, 0.5)?;
    let shape = TensorShape::new(&[1, 1])?;
    let forward_result = forward(&mut engine, workload, &shape, &[3.0], "batch-mse")?;

    // When: all-element MSE against zero reverses the exact authenticated prediction.
    let result = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0],
        },
        "batch-mse",
    )?;

    // Then: the scalar KAT, complete inventory, and conditional bias derivative are exact.
    assert_eq!(result.loss().to_bits(), 0.25_f32.to_bits());
    assert_eq!(result.input_gradient_shape(), &shape);
    assert_eq!(result.input_gradient_values(), &[0.0]);
    let gradients = result.gradient_registry();
    assert_eq!(gradients.len(), engine.parameter_registry().len());
    assert_eq!(
        gradients.source_parameter_generation_id(),
        engine.parameter_generation_id().as_str()
    );
    for (gradient, parameter) in gradients
        .entries()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        assert_eq!(gradient.canonical_name(), parameter.canonical_name());
        assert_eq!(gradient.shape(), parameter.shape());
        let expected = if gradient.canonical_name() == "output_projection.bias" {
            1.0_f32
        } else {
            0.0_f32
        };
        assert!(
            gradient
                .values()
                .iter()
                .all(|value| value.to_bits() == expected.to_bits())
        );
    }
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_match_softmax_kat_when_biasless_zero_model_runs_backward() -> Result<(), Box<dyn Error>> {
    // Given: two equal biasless logits and selected class one.
    let configuration =
        configuration_with_loss(1, 1, 1, 1, 2, false, LossIdentity::SoftmaxCrossEntropy)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.0, 0.0)?;
    let input_shape = TensorShape::new(&[1, 1])?;
    let class_shape = TensorShape::new(&[1])?;
    let forward_result = forward(&mut engine, workload, &input_shape, &[2.0], "batch-softmax")?;

    // When: the configured stable softmax loss and graph reversal execute.
    let result = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &[1],
        },
        "batch-softmax",
    )?;

    // Then: ln(2), zero upstream propagation, and the biasless inventory are exact.
    assert_eq!(result.loss().to_bits(), 2.0_f32.ln().to_bits());
    assert_eq!(result.input_gradient_values(), &[0.0]);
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
    assert!(result.gradient_registry().entries().iter().all(|entry| {
        entry
            .values()
            .iter()
            .all(|value| value.to_bits() == 0.0_f32.to_bits())
    }));
    Ok(())
}

#[test]
fn should_publish_complete_finite_inventory_when_asymmetric_multiblock_graph_reverses()
-> Result<(), Box<dyn Error>> {
    // Given: distinct input/model/intermediate widths and two residual blocks.
    let configuration = configuration(2, 3, 4, 2, 2, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.125, 0.05)?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let target_shape = TensorShape::new(&[1, 2])?;
    let forward_result = forward(
        &mut engine,
        workload,
        &input_shape,
        &[0.25, -0.75],
        "batch-asymmetric",
    )?;

    // When: the exact descending two-block graph executes against a finite MSE target.
    let result = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[-0.5, 0.25],
        },
        "batch-asymmetric",
    )?;

    // Then: every canonical parameter and input element has a fresh finite gradient.
    assert!(result.loss().is_finite());
    assert_eq!(result.input_gradient_shape(), &input_shape);
    assert!(
        result
            .input_gradient_values()
            .iter()
            .all(|value| value.is_finite())
    );
    assert_eq!(
        result.gradient_registry().len(),
        engine.parameter_registry().len()
    );
    for (gradient, parameter) in result
        .gradient_registry()
        .entries()
        .iter()
        .zip(engine.parameter_registry().entries())
    {
        assert_eq!(gradient.canonical_name(), parameter.canonical_name());
        assert_eq!(gradient.shape(), parameter.shape());
        assert!(gradient.values().iter().all(|value| value.is_finite()));
    }
    // And: one deep second-block parameter agrees with an independent central difference.
    let selected_name = "blocks.00000001.down_projection.weight";
    let analytic = result
        .gradient_registry()
        .get(selected_name)
        .ok_or("missing selected gradient")?
        .values()[0];
    let step = 0.001_f32;
    let mut losses = [0.0_f32; 2];
    for (slot, delta) in losses.iter_mut().zip([step, -step]) {
        let mut perturbed =
            constant_engine_with_delta(&configuration, 0.125, 0.05, selected_name, 0, delta)?;
        let output = forward(
            &mut perturbed,
            workload,
            &input_shape,
            &[0.25, -0.75],
            "batch-difference",
        )?;
        *slot = mean_squared_error(output.output_values(), &[-0.5, 0.25]);
    }
    let numerical = (losses[0] - losses[1]) / (2.0 * step);
    assert_finite_difference(analytic, numerical);
    Ok(())
}

#[test]
fn should_preserve_then_consume_only_the_exact_forward_authority() -> Result<(), Box<dyn Error>> {
    // Given: one successful prediction, a malformed target, and a matching target.
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = fixed_engine(&configuration, 0.0, None)?;
    let shape = TensorShape::new(&[1, 1])?;
    let malformed_shape = TensorShape::new(&[1])?;
    let target = CubeClGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.0],
    };
    let forward_result = forward(&mut engine, workload, &shape, &[2.0], "batch-authority")?;
    let mut foreign_engine = constant_engine(&configuration, 0.0, 0.0)?;
    let foreign_result = forward(
        &mut foreign_engine,
        workload,
        &shape,
        &[2.0],
        "batch-authority",
    )?;

    // When: target shape and batch checks fail before one matching call succeeds.
    let malformed = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &malformed_shape,
            values: &[0.0],
        },
        "batch-authority",
    );
    let wrong_batch = backward(&mut engine, &forward_result, &target, "batch-other");
    let foreign_allocation = backward(&mut engine, &foreign_result, &target, "batch-authority");
    assert!(matches!(
        malformed,
        Err(CubeClGraphBackwardError::TargetShapeMismatch)
    ));
    assert!(matches!(
        wrong_batch,
        Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(matches!(
        foreign_allocation,
        Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(engine.activation_cache().is_some());
    let matching = backward(&mut engine, &forward_result, &target, "batch-authority");
    let reused = backward(&mut engine, &forward_result, &target, "batch-authority");

    // Then: preflight preserves authority, success consumes it, and reuse is stale.
    assert!(matching.is_ok());
    assert!(matches!(
        reused,
        Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_consume_authority_without_partial_result_when_numerical_reverse_refuses()
-> Result<(), Box<dyn Error>> {
    // Given: a finite prediction and finite target whose squared error overflows.
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.0, 0.0)?;
    let shape = TensorShape::new(&[1, 1])?;
    let forward_result = forward(&mut engine, workload, &shape, &[1.0], "batch-overflow")?;

    // When: numerical reversal refuses after the authenticated authority was taken.
    let observed = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[f32::MAX],
        },
        "batch-overflow",
    );

    // Then: no partial result exists and both retained authority slots remain consumed.
    assert!(matches!(
        observed,
        Err(CubeClGraphBackwardError::Graph(
            CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::MeanSquaredErrorSquaredDifference,
                index: 0,
            }
        ))
    ));
    assert!(engine.activation_cache().is_none());
    assert!(forward(&mut engine, workload, &shape, &[1.0], "batch-after-error").is_ok());
    Ok(())
}

#[test]
fn should_own_backward_outputs_when_all_source_storage_is_dropped() -> Result<(), Box<dyn Error>> {
    // Given: caller-owned input and target storage inside a shorter lifetime.
    let shape = TensorShape::new(&[1, 1])?;
    let result = {
        let configuration = configuration(1, 1, 1, 1, 1, true)?;
        let workload = *configuration.workload_configuration().ok_or("workload")?;
        let mut engine = constant_engine(&configuration, 0.0, 0.5)?;
        let mut input = vec![3.0];
        let mut target = vec![0.0];
        let forward_result = forward(&mut engine, workload, &shape, &input, "batch-owned")?;
        let result = backward(
            &mut engine,
            &forward_result,
            &CubeClGraphTarget::MeanSquaredError {
                shape: &shape,
                values: &target,
            },
            "batch-owned",
        )?;
        input[0] = -1.0;
        target[0] = -1.0;
        result
    };

    // When: all source owners and their mutable buffers leave scope.

    // Then: the fresh result remains exact and independently owned.
    assert_eq!(result.loss().to_bits(), 0.25_f32.to_bits());
    assert_eq!(result.input_gradient_values(), &[0.0]);
    assert_eq!(
        result
            .gradient_registry()
            .get("output_projection.bias")
            .ok_or("missing bias gradient")?
            .values(),
        &[1.0]
    );
    Ok(())
}

fn mean_squared_error(prediction: &[f32], target: &[f32]) -> f32 {
    prediction
        .iter()
        .zip(target)
        .map(|(prediction, target)| {
            let difference = prediction - target;
            difference * difference
        })
        .sum::<f32>()
        / prediction.len() as f32
}

fn assert_finite_difference(analytic: f32, numerical: f32) {
    // Derived central-difference tolerance covers binary32 truncation at the declared 0.001 step;
    // changing the step or compute dtype requires this bound to be re-derived.
    let tolerance = 0.005 * analytic.abs().max(numerical.abs()).max(1.0);
    assert!(analytic.abs() > 1.0e-6);
    assert!((analytic - numerical).abs() <= tolerance);
}

#[test]
fn should_read_the_same_status_checks_when_backward_reverses_a_deeper_graph()
-> Result<(), Box<dyn Error>> {
    let mut status_reads = Vec::new();
    for block_count in [1, 3] {
        // Given: the same graph with one and with three blocks, after one forward pass.
        let configuration = configuration(1, 1, 1, block_count, 1, true)?;
        let workload = *configuration.workload_configuration().ok_or("workload")?;
        let mut engine = constant_engine(&configuration, 0.0, 0.5)?;
        let shape = TensorShape::new(&[1, 1])?;
        let forward_result = forward(&mut engine, workload, &shape, &[3.0], "batch-depth")?;
        crate::graph_support::take_status_reads();

        // When: the backward pass reverses every block.
        let reversed = backward(
            &mut engine,
            &forward_result,
            &CubeClGraphTarget::MeanSquaredError {
                shape: &shape,
                values: &[0.0],
            },
            "batch-depth",
        )?;
        status_reads.push(crate::graph_support::take_status_reads());
        assert_eq!(reversed.loss().to_bits(), 0.25_f32.to_bits());
    }

    // Then: the deeper graph launches more checks but waits for the device no more often.
    assert_eq!(status_reads[0], status_reads[1]);
    Ok(())
}
