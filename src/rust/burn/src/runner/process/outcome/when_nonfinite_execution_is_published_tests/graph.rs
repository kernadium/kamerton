//! Execute actual graph, checkpoint and cache guards before publishing their retained causes.

use super::*;
use crate::engine::{
    BurnGraphTarget, backward, dump_state, export_activation_cache, forward,
    forward_with_cache_retention, initialize_cpu_unregistered, load_state,
    restore_activation_cache,
};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use rstest::rstest;

fn engine() -> Result<crate::InitializedBurnEngine, Box<dyn Error>> {
    let configuration = crate::test_support::with_execution(
        crate::test_support::configuration_with_loss(
            true,
            kamerton_configuration::LossIdentity::MeanSquaredError,
        )?,
        &crate::engine::when_cpu_graph_is_executed_tests::execution("fp32"),
    )?;
    Ok(initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?)
}

#[rstest]
#[case::forward_nan(false, f32::NAN)]
#[case::forward_inf(false, f32::INFINITY)]
// 2^100 is finite, but its square is not.
#[case::forward_square_overflow(false, 1.267_650_6e30)]
#[case::backward_nan(true, f32::NAN)]
#[case::backward_inf(true, f32::INFINITY)]
fn should_publish_exit_three_with_unchanged_parameters_when_graph_detects_nonfinite(
    #[case] reverse: bool,
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: actual CPU parameters and ordinary forward/backward shapes.
    let mut engine = engine()?;
    let before = dump_state(&engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let failure = if reverse {
        let prediction = forward(&mut engine, &shape, &[0.25; 4], "nonfinite-publication")?;
        let target = BurnGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[fault; 4],
        };
        let error = backward(&mut engine, &prediction, &target, "nonfinite-publication")
            .err()
            .ok_or("nonfinite backward was admitted")?;
        super::super::execution_failure(error)
    } else {
        let error = forward(
            &mut engine,
            &shape,
            &[fault, 0.25, 0.25, 0.25],
            "nonfinite-publication",
        )
        .err()
        .ok_or("nonfinite forward was admitted")?;
        super::super::execution_failure(error)
    };
    // When: the real detected cause enters ordinary failed-result publication.
    publish_detected(if reverse { "backward" } else { "forward" }, failure)?;
    // Then: no publication/report failure replaces exit3 and parameter state is unchanged.
    assert_eq!(dump_state(&engine)?, before);
    Ok(())
}

#[rstest]
#[case::dump("dump-activations")]
#[case::reverse("backward-from-cache")]
fn should_publish_exit_three_with_unchanged_parameters_when_cache_guard_detects_nonfinite(
    #[case] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: actual exported primitive cache; one correctly shaped FP32 store contains NaN.
    let mut engine = engine()?;
    let before = dump_state(&engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let prediction =
        forward_with_cache_retention(&mut engine, &shape, &[0.25; 4], "cache-publication")?;
    let mut records = export_activation_cache(&engine, &prediction)?;
    replace_floating_word(&mut records, f32::NAN)?;
    // When: actual shared cache admission detects the invalid primitive before upload/adoption.
    let error = restore_activation_cache(&mut engine, records)
        .err()
        .ok_or("nonfinite cache admitted")?;
    publish_detected(verb, backward_from_cache::native::cache_failure(error))?;
    // Then: neither cached-backward nor immutable-dump publication commits invalid state.
    assert_eq!(dump_state(&engine)?, before);
    Ok(())
}

#[rstest]
#[case::nan(f32::NAN)]
#[case::infinity(f32::INFINITY)]
fn should_preserve_nested_load_cause_when_authenticated_checkpoint_contains_nonfinite(
    #[case] fault: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: real checkpoint bytes with a properly authenticated nonfinite parameter record.
    let mut engine = engine()?;
    let before = dump_state(&engine)?;
    let mut records = decode_tensorpack(
        before.bytes(),
        before.artifact().sha256(),
        TensorPackResourceBudget::new(before.bytes().len() as u64, 64, before.bytes().len() as u64),
    )?;
    replace_floating_word(&mut records, fault)?;
    let bytes = encode_tensorpack(records)?;
    let artifact = crate::BurnEngineStateArtifact::new(
        bytes.len() as u64,
        sha256_hex(&bytes),
        before.artifact().parameter_generation_id().clone(),
        before.artifact().parameter_fingerprint().clone(),
    )?;
    // When: actual loader authenticates the bytes, refuses before adoption, and retains its cause.
    let error = load_state(&mut engine, &bytes, &artifact)
        .err()
        .ok_or("nonfinite checkpoint admitted")?;
    let failure = training_state::errors::load(
        crate::BurnOptimizerStateLoadError::ParameterCheckpoint(error),
    );
    publish_detected("train-step", failure)?;
    // Then: loader nonfinite is exit3, not old catch-all exit1; exact live checkpoint survives.
    assert_eq!(dump_state(&engine)?, before);
    Ok(())
}

fn replace_floating_word(records: &mut [TensorRecord], fault: f32) -> Result<(), Box<dyn Error>> {
    let row = records
        .iter_mut()
        .find(|row| row.data_type() == ElementDataType::Binary32)
        .ok_or("FP32 record absent")?;
    let mut payload = row.payload().to_vec();
    payload[..4].copy_from_slice(&fault.to_le_bytes());
    *row = TensorRecord::new(
        row.name().clone(),
        row.data_type(),
        row.dimensions().to_vec(),
        payload,
    )?;
    Ok(())
}
