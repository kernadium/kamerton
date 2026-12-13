//! Independent complete-graph witnesses for rust_burn's public forward operation.

use std::{error::Error, io};

use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::TensorShape;

use super::*;
pub(super) use crate::test_support::configuration_with_loss;
use crate::{BurnGraphError, BurnGraphTensorRole};

#[test]
fn should_refuse_host_owner_without_cache_when_complete_graph_forward_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: a complete model initialized on the distinct host-only owner.
    let configuration = configuration(true)?;
    let mut engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(0)?,
    )?;
    let input_shape = shape([2, 2])?;

    // When: the ROCm-only public forward operation receives that owner.
    let observed = forward(&mut engine, &input_shape, &[1.0, 2.0, 3.0, 4.0], "batch-1");

    // Then: route admission refuses before any prediction or cache is published.
    assert!(matches!(
        observed,
        Err(BurnGraphForwardError::ExecutionPrerequisite {
            source: BurnRmsNormTrainingError::WrongRuntimeRoute,
        })
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_preserve_empty_cache_when_complete_graph_input_is_refused() -> Result<(), Box<dyn Error>>
{
    // Given: a physical owner with no outstanding authority.
    let configuration = configuration(true)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let wrong_shape = shape([2, 1])?;
    let input_shape = shape([2, 2])?;

    // When: shape and finite-value admission are refused before graph construction.
    let wrong_shape_result = forward(&mut engine, &wrong_shape, &[1.0, 2.0], "batch-1");
    let nonfinite_result = forward(
        &mut engine,
        &input_shape,
        &[1.0, 2.0, f32::NAN, 4.0],
        "batch-1",
    );

    // Then: both exact refusals leave the one-use cache slot empty.
    assert!(matches!(
        wrong_shape_result,
        Err(BurnGraphForwardError::InputShapeMismatch {
            expected: [2, 2],
            actual: [2, 1],
        })
    ));
    assert!(matches!(
        nonfinite_result,
        Err(BurnGraphForwardError::Graph {
            source: BurnGraphError::NonFiniteHostInput {
                role: BurnGraphTensorRole::DenseInput,
                index: 2,
            },
        })
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[rstest::rstest]
#[case::rocm_bf16_unbiased(false)]
#[case::rocm_bf16_biased(true)]
fn should_match_repeated_block_reference_when_both_output_heads_forward(
    #[case] output_bias: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: both admitted head choices over the same asymmetric two-block input.
    let input = [1.0_f32, -2.0, 3.0, 0.5];
    let input_shape = shape([2, 2])?;
    let configuration = configuration(output_bias)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let expected = manual_reference::evaluate_mse(&engine, &input, &[0.0; 4])?;

    // When: rust_burn executes input projection, both blocks, final norm, and the selected head.
    let observed = forward(&mut engine, &input_shape, &input, "batch-2")?;

    // Then: the stored prediction and exact retained authority match independent evaluation.
    assert_eq!(observed.output_shape().dimensions(), &[2, 2]);
    manual_reference::assertions::assert_binary32_bits(
        observed.output_values(),
        &expected.prediction,
    );
    assert_eq!(
        observed.parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_eq!(observed.batch_identity(), "batch-2");
    assert_eq!(observed.activation_data_type().identifier(), "bf16");
    assert_eq!(observed.fusion_enabled(), cfg!(feature = "fusion"));
    let cache = engine
        .activation_cache()
        .ok_or_else(|| io::Error::other("forward did not retain its cache"))?;
    assert_eq!(
        cache.parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_eq!(cache.batch_identity(), "batch-2");
    assert_eq!(cache.logical_record_count(), 7 + usize::from(output_bias));

    // And: a failed replacement preserves the prior authority and public prediction.
    let failed_replacement = forward(
        &mut engine,
        &input_shape,
        &[f32::NAN, -2.0, 3.0, 0.5],
        "batch-3",
    );
    assert!(matches!(
        failed_replacement,
        Err(BurnGraphForwardError::Graph {
            source: BurnGraphError::NonFiniteHostInput {
                role: BurnGraphTensorRole::DenseInput,
                index: 0,
            },
        })
    ));
    assert_eq!(
        engine
            .activation_cache()
            .map(BurnActivationCache::batch_identity),
        Some("batch-2")
    );
    assert_eq!(observed.batch_identity(), "batch-2");

    // And: only a complete later success supersedes the prior one-use authority.
    let replacement = forward(&mut engine, &input_shape, &input, "batch-3")?;
    assert_eq!(replacement.batch_identity(), "batch-3");
    assert_eq!(
        engine
            .activation_cache()
            .map(BurnActivationCache::batch_identity),
        Some("batch-3")
    );
    Ok(())
}

pub(super) fn shape(dimensions: [u64; 2]) -> Result<TensorShape, Box<dyn Error>> {
    Ok(TensorShape::new(&dimensions)?)
}

pub(super) fn configuration(output_bias: bool) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    configuration_with_loss(output_bias, LossIdentity::MeanSquaredError)
}

#[rstest::rstest]
#[case::mse(LossIdentity::MeanSquaredError)]
#[case::ce(LossIdentity::SoftmaxCrossEntropy)]
fn should_bind_manual_reference_configuration_to_the_actual_burn_offer_without_device_execution(
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: the two existing independent backward references' MSE and CE source configurations.
    let configuration = configuration_with_loss(false, loss)?;
    // When: the existing witness helper rebinds only the engine-owned execution identity.
    let value = kamerton_contracts::v1::parse_json(&configuration.serialize()?)?;
    let execution = kamerton_contracts::v1::snapshot_json::field(&value, "execution_configuration")
        .ok_or("manual reference execution absent")?;
    // Then: the actual production offer, not an educational alias, binds both references.
    assert_eq!(
        kamerton_contracts::v1::canonicalize_protocol_json(&execution)?,
        kamerton_contracts::v1::canonicalize_protocol_json(
            &crate::process::test_admitted_execution().to_protocol_json()
        )?
    );
    assert_eq!(
        configuration.execution_configuration().configuration_id(),
        "rust_burn_rocm_bf16"
    );
    assert_eq!(
        configuration
            .workload_configuration()
            .ok_or("manual workload absent")?
            .loss_identity(),
        Some(loss)
    );
    Ok(())
}
