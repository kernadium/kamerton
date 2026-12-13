//! Public CPU owner controls; GPU routes use the same owner with separately scheduled evidence.

use super::*;
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, WorkloadConfiguration,
    serialize_configuration,
};
use std::error::Error;

pub(super) fn engine(
    dtype: &str,
    bias: bool,
    seed: u64,
) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let source = crate::test_support::with_execution(
        crate::test_support::configuration_with_loss(bias, LossIdentity::MeanSquaredError)?,
        &super::super::when_cpu_graph_is_executed_tests::execution(dtype),
    )?;
    let record = ConfigurationRecord::new(
        *source.model_configuration(),
        None,
        source.execution_configuration().clone(),
        Some(WorkloadConfiguration::new(2, None)?),
    );
    let bytes = serialize_configuration(&record)?;
    let admitted = AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )?;
    Ok(super::super::initialize_cpu_unregistered(
        &admitted,
        &crate::test_support::initialization_input(seed)?,
    )?)
}

#[rstest::rstest]
fn should_refuse_loss_or_backward_authority_when_constructing_a_prediction_only_owner(
    #[values(false, true)] retained: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: either a configured loss or a live actual forward/backward authority.
    let mut source = engine("bf16", false, 7)?;
    if retained {
        let _forward = super::super::forward(
            &mut source,
            &TensorShape::new(&[2, 2])?,
            &[0.25; 4],
            "retained",
        )?;
        assert!(source.activation_cache().is_some());
    } else {
        source.workload_configuration = Some(WorkloadConfiguration::new(
            2,
            Some(LossIdentity::MeanSquaredError),
        )?);
    }
    // When: callers try to consume that owner as a weights-only predictor.
    let observed = BurnResidentPredictionOwner::new(source);
    // Then: inference cannot inherit training or backward authority.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::TrainingAuthority)
    ));
    Ok(())
}

#[rstest::rstest]
fn should_reuse_prepared_weights_scales_and_bias_when_distinct_inputs_cycle(
    #[values("bf16", "fp32")] dtype: &str,
    #[values(false, true)] bias: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one prepared prediction owner and one independent ordinary no-cache owner.
    let source = engine(dtype, bias, 7)?;
    let before = super::super::cached_primitives::preparation_observation::counts();
    let mut owner = BurnResidentPredictionOwner::new(source)?;
    let prepared = super::super::cached_primitives::preparation_observation::counts();
    let blocks = u64::try_from(owner.engine.model_configuration.block_count())?;
    assert_eq!(prepared.0 - before.0, 2 + 3 * blocks);
    assert_eq!(prepared.1 - before.1, blocks + 1 + u64::from(bias));
    let mut ordinary = engine(dtype, bias, 7)?;
    let shape = TensorShape::new(&[2, 2])?;
    let inputs = [[0.25, -0.5, 0.75, 1.0], [-0.5, 0.75, 1.0, -0.25]];
    // When: two full distinct-input cycles execute their actual library projections.
    for (ordinal, input) in inputs.iter().cycle().take(4).enumerate() {
        let before = super::super::cached_primitives::preparation_observation::counts();
        let _prior_widenings =
            super::super::cached_primitives::preparation_observation::take_flex_weight_widenings();
        let actual = owner.predict(&shape, input, "resident-cycle")?;
        assert_eq!(
            super::super::cached_primitives::preparation_observation::take_flex_weight_widenings(),
            0,
            "Flex must not widen a prepared projection weight during prediction"
        );
        assert_eq!(
            super::super::cached_primitives::preparation_observation::counts(),
            before,
            "a resident forward must not prepare matrices, scales or bias again"
        );
        let (expected, _loss) = super::super::graph_forward::forward_without_retention(
            &mut ordinary,
            &shape,
            input,
            "ordinary-cycle",
            None,
        )?;
        // Then: preparation never repeats and every output bit equals the existing graph route.
        assert_eq!(
            actual
                .output_values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .output_values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(owner.completed_forward_count(), ordinal as u64 + 1);
        assert!(owner.engine.activation_cache().is_none());
    }
    let products = owner
        .engine
        .prediction_parameters
        .as_ref()
        .ok_or("prepared")?
        .projection_context
        .completed();
    assert_eq!(
        products,
        4 * (2 + 3 * owner.engine.model_configuration.block_count() as u64)
    );
    Ok(())
}

#[test]
fn should_refuse_cached_outputs_in_repeated_cycles_when_actual_matrix_work_is_skipped()
-> Result<(), Box<dyn Error>> {
    // Given: four actually completed predictions retained only as planted cache inputs.
    let mut owner = BurnResidentPredictionOwner::new(engine("bf16", true, 7)?)?;
    let shape = TensorShape::new(&[2, 2])?;
    let mut cached = Vec::new();
    for value in [0.25, -0.5, 0.25, -0.5] {
        cached.push(owner.predict(&shape, &[value; 4], "actual-cycle")?);
    }
    let blocks = u64::try_from(owner.engine.model_configuration.block_count())?;
    let expected_products = 2 + 3 * blocks;
    // When: two repeated cycles return prior outputs without executing projections.
    for prediction in cached {
        let observed = owner.execute(&shape, &[0.25; 4], "cached-cycle", |_, _, _, _| {
            Ok(prediction)
        });
        // Then: equal-shaped and previously valid results cannot satisfy the production witness.
        assert!(matches!(
            observed,
            Err(BurnResidentPredictionError::ProjectionWitness {
                expected,
                observed: Some(0)
            }) if expected == expected_products
        ));
        assert_eq!(owner.completed_forward_count(), 4);
    }
    Ok(())
}

#[test]
fn should_refuse_stale_preparation_when_weights_change_outside_the_prediction_owner()
-> Result<(), Box<dyn Error>> {
    // Given: an owner whose private master registry is deliberately replaced without preparation.
    let mut owner = BurnResidentPredictionOwner::new(engine("bf16", false, 7)?)?;
    owner.engine.parameter_registry = engine("bf16", false, 9)?.parameter_registry;
    // When: the ordinary public prediction checks prepared generation authority.
    let observed = owner.predict(&TensorShape::new(&[2, 2])?, &[0.25; 4], "stale");
    // Then: stale cached weights are refused instead of silently refreshed or reused.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::StaleGeneration)
    ));
    assert_eq!(owner.completed_forward_count(), 0);
    Ok(())
}
