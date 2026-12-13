//! Existing native route controls for immutable export and fresh cached-output reversal.

use super::*;
use crate::engine::manual_reference::assertions::assert_binary32_bits;
use crate::engine::when_graph_forward_is_exercised_tests::{configuration_with_loss, shape};
use crate::engine::{
    BurnGraphBackwardError, BurnGraphBackwardResult, BurnGraphTarget, backward,
    initialize_rocm_unregistered,
};
use kamerton_configuration::LossIdentity;
use std::error::Error;

#[rstest::rstest]
#[case::mse_unbiased(LossIdentity::MeanSquaredError, false)]
#[case::mse_biased(LossIdentity::MeanSquaredError, true)]
#[case::ce_unbiased(LossIdentity::SoftmaxCrossEntropy, false)]
#[case::ce_biased(LossIdentity::SoftmaxCrossEntropy, true)]
fn should_preserve_live_trajectories_and_fresh_one_use_receipts_when_each_cache_is_restored(
    #[case] loss: LossIdentity,
    #[case] bias: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: each existing configured loss/head pair and the same asymmetric two-block input.
    let prediction_shape = shape([2, 2])?;
    let class_shape = TensorShape::new(&[2])?;
    let mse = [0.25, -0.5, 1.5, 0.75];
    let classes = [0, 1];
    eprintln!("burn-cache-phase:start loss={loss:?} output_bias={bias}");
    let configuration = configuration_with_loss(bias, loss)?;
    let seed = crate::test_support::initialization_input(0)?;
    let mut engine = initialize_rocm_unregistered(&configuration, &seed, 0)?;
    // When: the cache-retaining and ordinary forward routes each execute the same graph.
    let live = forward_with_cache_retention(
        &mut engine,
        &prediction_shape,
        &[1.0, -2.0, 3.0, 0.5],
        "cache-batch",
    )?;
    eprintln!("burn-cache-phase:forward_complete");
    let records = export_activation_cache(&engine, &live)?;
    eprintln!("burn-cache-phase:export_complete records={}", records.len());
    let target = match loss {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &prediction_shape,
            values: &mse,
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &classes,
        },
    };
    let cached = backward(&mut engine, &live, &target, "cache-batch")?;
    let expected = ordinary_reverse(&configuration, &seed, &prediction_shape, &target)?;
    // Then: retaining cached outputs preserves the original uncaptured trajectory bitwise.
    assert_trajectory(&cached, &expected);
    eprintln!("burn-cache-phase:live_reverse_complete");
    assert!(matches!(
        export_activation_cache(&engine, &live),
        Err(ActivationCacheError::Authority)
    ));
    let mut restored = initialize_rocm_unregistered(&configuration, &seed, 0)?;
    assert_fresh_reversals(&mut restored, &live, records, &target, &expected)?;
    eprintln!("burn-cache-phase:complete loss={loss:?} output_bias={bias}");
    Ok(())
}

fn assert_trajectory(observed: &BurnGraphBackwardResult, expected: &BurnGraphBackwardResult) {
    assert_eq!(
        observed.input_gradient_shape(),
        expected.input_gradient_shape()
    );
    for (observed, expected) in observed
        .gradient_registry()
        .entries()
        .iter()
        .zip(expected.gradient_registry().entries())
    {
        assert_eq!(observed.shape(), expected.shape());
    }
    kamerton_device_support::test_support::assert_backward_trajectory_bits(
        observed.loss(),
        expected.loss(),
        observed.input_gradient_values(),
        expected.input_gradient_values(),
        observed
            .gradient_registry()
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.values())),
        expected
            .gradient_registry()
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.values())),
    );
}
fn assert_fresh_reversals(
    restored: &mut InitializedBurnEngine,
    live: &BurnGraphForwardResult,
    records: Vec<kamerton_tensorpack::TensorRecord>,
    target: &BurnGraphTarget<'_>,
    expected: &BurnGraphBackwardResult,
) -> Result<(), Box<dyn Error>> {
    // When: authenticated primitive bytes produce a fresh native backward graph, not a replay.
    let (first, batch) = restore_activation_cache(restored, records.clone())?;
    eprintln!("burn-cache-phase:restore_complete");
    assert_binary32_bits(first.output_values(), live.output_values());
    assert!(matches!(
        backward(restored, live, target, &batch),
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    let mut incomplete = records.clone();
    incomplete.pop();
    assert!(restore_activation_cache(restored, incomplete).is_err());
    let observed = backward(restored, &first, target, &batch)?;
    // Then: all stored outputs/gradients match the live path bitwise, and authority is one-use.
    assert_trajectory(&observed, expected);
    assert!(matches!(
        backward(restored, &first, target, &batch),
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    let (second, batch) = restore_activation_cache(restored, records)?;
    assert!(matches!(
        backward(restored, &first, target, &batch),
        Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority)
    ));
    assert_trajectory(&backward(restored, &second, target, &batch)?, expected);
    Ok(())
}

fn ordinary_reverse(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    seed: &kamerton_configuration::AuthenticatedInitializationInput,
    input_shape: &TensorShape,
    target: &BurnGraphTarget<'_>,
) -> Result<BurnGraphBackwardResult, Box<dyn Error>> {
    let mut engine = initialize_rocm_unregistered(configuration, seed, 0)?;
    let forward = forward(
        &mut engine,
        input_shape,
        &[1.0, -2.0, 3.0, 0.5],
        "cache-batch",
    )?;
    Ok(backward(&mut engine, &forward, target, "cache-batch")?)
}
