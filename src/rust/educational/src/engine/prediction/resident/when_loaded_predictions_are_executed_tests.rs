//! Exact ordinary parity, once-bound stores, generation adoption and independent negative controls.

use super::*;
use crate::configuration::LossIdentity;
use crate::engine::graph_execution::graph_state::parameter_preparation_count;
use crate::engine::graph_execution::graph_test_support::{binary32, engine, model};
use crate::engine::when_prediction_is_executed_tests::words;
use crate::engine::{ParameterGenerationId, ParameterUpdate, forward, predict};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32(EducationalExecutionProfile::Binary32Diagnostic)]
#[case::bf16(EducationalExecutionProfile::BFloat16Conformance)]
fn should_reuse_prepared_weights_and_k_inputs_for_n_actual_normal_forwards(
    #[case] profile: EducationalExecutionProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: an independent ordinary owner and one loaded, biased, one-block owner.
    let model = model(true, 2, 0.25)?;
    let workload = WorkloadConfiguration::new(2, None)?;
    let ordinary = engine(model)?;
    let before = parameter_preparation_count();
    let mut loaded = ResidentPredictionOwner::new(engine(model)?, workload, profile)?;
    assert_eq!(parameter_preparation_count(), before + 1);
    let batches = [
        binary32(&[0.25, -0.5], &[2, 1])?,
        binary32(&[-0.5, 0.75], &[2, 1])?,
    ];
    let bound = batches
        .iter()
        .map(|input| {
            loaded.bind_input(
                &input
                    .view()
                    .map_err(|_| OperatorError::UnsupportedViewOrDType)?,
            )
        })
        .collect::<Result<Vec<_>, GraphExecutionError>>()?;
    // When: K=2 already-bound batches serve N=4 actual ordinary predictions.
    for ordinal in 0..4 {
        let expected = predict(
            &ordinary,
            workload,
            &batches[ordinal % 2].view()?,
            None,
            profile,
        )?;
        let parameters = parameter_preparation_count();
        let inputs = graph_forward::input_preparation_count();
        let actual = loaded.predict(&bound[ordinal % 2])?;
        // Then: stores match exactly, both preparation witnesses stay fixed, and native completions fire.
        assert_eq!(words(actual.output()?)?, words(expected.output()?)?);
        assert_eq!(parameter_preparation_count(), parameters);
        assert_eq!(graph_forward::input_preparation_count(), inputs);
        assert_eq!(loaded.completed_forward_count(), ordinal as u64 + 1);
        assert_eq!(
            loaded.completed_projection_count(),
            (ordinal as u64 + 1) * (2 + 3 * model.block_count() as u64)
        );
        assert!(loaded.engine.activation_cache.is_none() && loaded.engine.forward_state.is_none());
    }
    // Independent firing control: the ordinary entry really rematerializes parameters and input.
    let preparations = parameter_preparation_count();
    let inputs = graph_forward::input_preparation_count();
    let _ordinary = predict(&ordinary, workload, &batches[0].view()?, None, profile)?;
    assert_eq!(parameter_preparation_count(), preparations + 1);
    assert_eq!(graph_forward::input_preparation_count(), inputs + 1);
    Ok(())
}

#[rstest]
#[case::fp32(EducationalExecutionProfile::Binary32Diagnostic)]
#[case::bf16(EducationalExecutionProfile::BFloat16Conformance)]
fn should_replace_prepared_bias_atomically_and_preserve_it_after_refused_adoption(
    #[case] profile: EducationalExecutionProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: a loaded biased model, one bound input and an independently updated generation.
    let model = model(true, 1, 0.25)?;
    let workload = WorkloadConfiguration::new(1, None)?;
    let mut owner = ResidentPredictionOwner::new(engine(model)?, workload, profile)?;
    let input = binary32(&[2.0], &[1, 1])?;
    let bound = owner.bind_input(&input.view()?)?;
    let first = words(owner.predict(&bound)?.output()?)?;
    let mut replacement = engine(model)?;
    let mut values = replacement
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.values().to_vec())
        .collect::<Vec<_>>();
    *values.last_mut().ok_or("bias")? = vec![0.5];
    ParameterUpdate::prepare(
        &replacement,
        ParameterGenerationId::parse("b".repeat(64))?,
        values,
    )?
    .adopt(&mut replacement)?;
    let expected = predict(&replacement, workload, &input.view()?, None, profile)?;
    // When: adoption prepares the replacement before publishing it; a later outstanding owner refuses.
    let preparations = parameter_preparation_count();
    owner.adopt(replacement)?;
    assert_eq!(parameter_preparation_count(), preparations + 1);
    let generation = owner.parameter_generation_id().to_owned();
    let actual = words(owner.predict(&bound)?.output()?)?;
    assert_ne!(actual, first);
    assert_eq!(actual, words(expected.output()?)?);
    let mut outstanding = engine(model)?;
    let _authority = forward(
        &mut outstanding,
        workload,
        &input.view()?,
        "outstanding",
        profile,
    )?;
    assert!(owner.adopt(outstanding).is_err());
    // Then: the replacement generation/bias and lifetime counters survive refusal unchanged.
    assert_eq!(owner.parameter_generation_id(), generation);
    assert_eq!(words(owner.predict(&bound)?.output()?)?, actual);
    Ok(())
}

#[test]
fn should_refuse_loss_outstanding_authority_bad_input_and_foreign_profile()
-> Result<(), Box<dyn Error>> {
    // Given: loss-bearing and outstanding reverse owners are not prediction-only generations.
    let model = model(true, 1, 0.25)?;
    let profile = EducationalExecutionProfile::Binary32Diagnostic;
    let loss = WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?;
    assert!(ResidentPredictionOwner::new(engine(model)?, loss, profile).is_err());
    let workload = WorkloadConfiguration::new(1, None)?;
    let input = binary32(&[1.0], &[1, 1])?;
    let mut outstanding = engine(model)?;
    let _authority = forward(
        &mut outstanding,
        workload,
        &input.view()?,
        "retained",
        profile,
    )?;
    assert!(ResidentPredictionOwner::new(outstanding, workload, profile).is_err());
    // When: invalid input or a batch bound for another profile reaches the actual owner.
    let mut owner = ResidentPredictionOwner::new(engine(model)?, workload, profile)?;
    assert!(
        owner
            .bind_input(&binary32(&[f32::NAN], &[1, 1])?.view()?)
            .is_err()
    );
    let other = ResidentPredictionOwner::new(
        engine(model)?,
        workload,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    assert!(owner.predict(&other.bind_input(&input.view()?)?).is_err());
    // Then: neither path can advance actual completed-forward/projection counts.
    assert_eq!(owner.completed_forward_count(), 0);
    assert_eq!(owner.completed_projection_count(), 0);
    Ok(())
}
