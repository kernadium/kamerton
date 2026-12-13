//! Resident library lifetime and planted cached-return controls, independent of runner transport.

use super::*;
use crate::engine::{
    ComputeProfile, Parameters,
    test_support::{Fixture, engine, portable_engine},
};
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, WorkloadConfiguration, serialize_configuration,
};
use rstest::rstest;
use std::error::Error;

fn prediction_engine(profile: ComputeProfile) -> Result<Engine, Box<dyn Error>> {
    let mut fixture = Fixture::tiny(profile)?;
    fixture.matrix_value = 0.125;
    fixture.varied_parameters = true;
    prediction_engine_from_fixture(fixture)
}

pub(super) fn prediction_engine_from_fixture(fixture: Fixture) -> Result<Engine, Box<dyn Error>> {
    let original = engine(fixture)?;
    let batch = original
        .configuration
        .workload_configuration()
        .ok_or("workload absent")?
        .batch_size();
    let record = ConfigurationRecord::new(
        original.model(),
        None,
        original.configuration.execution_configuration().clone(),
        Some(WorkloadConfiguration::new(batch, None)?),
    );
    let bytes = serialize_configuration(&record)?;
    let configuration = AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )?;
    Ok(portable_engine(original.parameters, configuration, 1)?)
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_reuse_prepared_weights_without_backward_authority_when_distinct_inputs_cycle(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: one prepared weights-only model and an independent ordinary cache-retaining caller.
    let mut ordinary = prediction_engine(profile)?;
    let mut owner = ResidentPredictionOwner::new(prediction_engine(profile)?)?;
    let prepared = owner.engine.compute_parameters.as_ptr();
    let inputs = [vec![0.25, -0.5, 0.75, 1.0], vec![-0.5, 0.75, 1.0, -0.25]];
    let bound = inputs
        .iter()
        .map(|input| owner.bind_input(input.clone(), 2))
        .collect::<Result<Vec<_>, _>>()?;
    let _setup_reads = crate::engine::parameters::take_bias_reads();
    // When: two complete distinct-input cycles execute through the normal library API.
    for (ordinal, input) in inputs.iter().cycle().take(4).enumerate() {
        let expected = ordinary
            .forward(input.clone(), 2, "ordinary")?
            .output()
            .record("output")?;
        let actual = owner
            .predict(&bound[ordinal % bound.len()])?
            .record("output")?;
        // Then: every bit matches existing math and every projection actually completed.
        assert_eq!(actual, expected);
        assert_eq!(owner.completed_forward_count(), ordinal as u64 + 1);
        assert_eq!(owner.engine.compute_parameters.as_ptr(), prepared);
        assert!(owner.engine.forward_state().is_none());
    }
    // Actual bias-store reads are observed, including clones and inline load() helper bypasses.
    // finish separately cannot access that store: its head accepts only the prepared wide bias.
    assert_eq!(crate::engine::parameters::take_bias_reads(), 0);
    assert_eq!(owner.completed_products.load(Ordering::Relaxed), 20);
    Ok(())
}

#[test]
fn should_refuse_cached_returns_in_repeated_cycles_when_projection_work_is_skipped()
-> Result<(), Box<dyn Error>> {
    // Given: a real owner that has already completed two minimal cycles.
    let mut owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    let bound = [0.25, -0.5]
        .into_iter()
        .map(|value| owner.bind_input(vec![value; 4], 2))
        .collect::<Result<Vec<_>, _>>()?;
    for input in bound.iter().cycle().take(4) {
        let _output = owner.predict(input)?;
    }
    // When: a planted cache substitutes an existing-shaped result without kernel execution.
    let mut destination = owner.allocate_output()?;
    let unchanged_destination = destination.record("output")?;
    for _cycle in 0..2 {
        let observed = owner.execute(
            &bound[0],
            &mut destination,
            |_engine, _input, _workspace| Ok(()),
        );
        // Then: the production witness refuses equal-shaped cached output and counts no completion.
        assert!(matches!(observed, Err(EngineError::ExecutionInvariant)));
        assert_eq!(owner.completed_forward_count(), 4);
        assert_eq!(destination.record("output")?, unchanged_destination);
    }
    Ok(())
}

#[test]
fn should_refresh_only_new_authenticated_weights_when_external_generation_is_adopted()
-> Result<(), Box<dyn Error>> {
    // Given: a loaded model and a separately initialized authenticated replacement generation.
    let mut owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    let replacement = Parameters::initialize(owner.engine.model(), 9)?.dump()?;
    let input = owner.bind_input(vec![0.25; 4], 2)?;
    let scratch_backing = owner.workspace.backing_stores();
    let old_output = owner.predict(&input)?;
    let old = old_output.record("output")?;
    let _setup_reads = crate::engine::parameters::take_bias_reads();
    // When: replacement and stale re-adoption use the ordinary library checkpoint interface.
    owner.adopt_parameters(replacement.bytes(), replacement.artifact())?;
    assert_eq!(crate::engine::parameters::take_bias_reads(), 2);
    assert_eq!(
        owner.engine.compute_bias.as_deref(),
        Some([0.0_f32; 2].as_slice())
    );
    let next = owner.predict(&input)?.record("output")?;
    let stale = owner.adopt_parameters(replacement.bytes(), replacement.artifact());
    // Then: new values execute and same-generation adoption refuses.
    assert_ne!(old, next);
    assert!(matches!(stale, Err(EngineError::Authority)));
    assert_eq!(owner.predict(&input)?.record("output")?, next);
    assert_eq!(owner.workspace.backing_stores(), scratch_backing);
    assert_eq!(old_output.record("output")?, old);
    Ok(())
}

#[test]
fn should_refuse_stale_weights_when_resident_prediction_is_called() -> Result<(), Box<dyn Error>> {
    // Given: an owner and deliberately unadopted replacement of its private master state.
    let mut owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    let input = owner.bind_input(vec![0.0; 4], 2)?;
    owner.engine.parameters = Parameters::initialize(owner.engine.model(), 9)?;
    // When: prediction sees a master generation different from its prepared compute stores.
    let observed = owner.predict(&input);
    // Then: stale mutation never becomes a successful prediction or refreshes implicitly.
    assert!(matches!(observed, Err(EngineError::ExecutionInvariant)));
    assert_eq!(owner.completed_forward_count(), 0);
    Ok(())
}

#[test]
fn should_keep_prepared_weights_when_new_generation_bytes_reach_the_tensorpack_parser_and_fail()
-> Result<(), Box<dyn Error>> {
    // Given: a distinct generation with matching declared extent/hash but invalid TensorPack bytes.
    let mut owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    let input = owner.bind_input(vec![0.25; 4], 2)?;
    let previous = owner.predict(&input)?.record("output")?;
    let scratch_backing = owner.workspace.backing_stores();
    let replacement = Parameters::initialize(owner.engine.model(), 9)?.dump()?;
    let invalid = vec![0_u8; replacement.bytes().len()];
    let authority = EngineStateArtifact::new(
        invalid.len() as u64,
        kamerton_cryptography::sha256_hex(&invalid),
        replacement.artifact().parameter_generation_id().clone(),
        replacement.artifact().parameter_fingerprint_sha256(),
    )?;
    // When: malformed content passes the owner's generation and codec byte-authentication checks.
    let observed = owner.adopt_parameters(&invalid, &authority);
    // Then: the actual TensorPack parser refuses and the old generation/prepared bias stay live.
    assert!(matches!(
        observed,
        Err(EngineError::Parameters(
            kamerton_host_parameters::EngineStateError::TensorPack(_),
        ))
    ));
    assert_eq!(owner.predict(&input)?.record("output")?, previous);
    assert_eq!(owner.workspace.backing_stores(), scratch_backing);
    Ok(())
}

#[test]
fn should_refuse_a_wrong_batch_without_completing_a_resident_forward() -> Result<(), Box<dyn Error>>
{
    // Given: a loaded owner configured for exactly two examples.
    let owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    // When: a different input batch is requested.
    let observed = owner.bind_input(vec![0.0; 6], 3);
    // Then: caller shape is a usage/shape refusal and no model work completes.
    assert!(matches!(observed, Err(EngineError::Shape)));
    assert_eq!(owner.completed_forward_count(), 0);
    Ok(())
}

#[test]
fn should_refuse_training_owners_when_weights_only_lifetime_is_required()
-> Result<(), Box<dyn Error>> {
    // Given: an ordinary training-configured engine containing an optimizer policy.
    let training = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    // When: that owner is offered as a weights-only inference lifetime.
    let observed = ResidentPredictionOwner::new(training);
    // Then: no optimizer or backward-state owner enters the resident prediction surface.
    assert!(matches!(observed, Err(EngineError::Authority)));
    Ok(())
}

#[test]
fn should_observe_inline_bias_conversion_when_the_preparation_helper_is_bypassed()
-> Result<(), Box<dyn Error>> {
    // Given: a prepared BF16 bias store, with a cloned handle to bypass the builder deliberately.
    let owner = ResidentPredictionOwner::new(prediction_engine(ComputeProfile::BFloat16)?)?;
    let bias = owner
        .engine
        .compute_parameters
        .last()
        .ok_or("bias absent")?
        .clone();
    let _setup_reads = crate::engine::parameters::take_bias_reads();
    // When: a planted inline conversion directly loads each scalar without the preparation helper.
    let widened = (0..bias.shape().1)
        .map(|index| bias.load(index))
        .collect::<Vec<_>>();
    // Then: the actual conversion-boundary witness fires even through a cloned tensor.
    assert_eq!(widened.len(), 2);
    assert_eq!(crate::engine::parameters::take_bias_reads(), 2);
    Ok(())
}

#[rstest]
#[case::fp32_nan(ComputeProfile::Binary32, f32::NAN)]
#[case::bf16_nan(ComputeProfile::BFloat16, f32::NAN)]
#[case::bf16_store_overflow(ComputeProfile::BFloat16, f32::MAX)]
fn should_refuse_nonfinite_bound_input_before_any_prediction_can_execute(
    #[case] profile: ComputeProfile,
    #[case] value: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: a loaded owner and an input that is invalid at its producing-store boundary.
    let owner = ResidentPredictionOwner::new(prediction_engine(profile)?)?;
    // When: binding attempts the single validation/conversion before any cycle can start.
    let observed = owner.bind_input(vec![value; 4], 2);
    // Then: no partially bound input or completed graph can escape the typed numerical failure.
    assert!(matches!(observed, Err(EngineError::NonFinite)));
    assert_eq!(owner.completed_forward_count(), 0);
    Ok(())
}
