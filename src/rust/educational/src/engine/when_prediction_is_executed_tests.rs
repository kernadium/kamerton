//! Exact parity and no-retention law for output-only graph execution.

use super::graph_execution::graph_test_support::{binary32, engine, model};
use super::{GraphOutputView, GraphTarget, backward, forward, predict};
use crate::configuration::{LossIdentity, WorkloadConfiguration};
use crate::data_type::Tensor;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::TensorShape;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_mse_bias(false, false, true)]
#[case::bf16_mse_bias(true, false, true)]
#[case::fp32_ce_biasless(false, true, false)]
#[case::bf16_ce_biasless(true, true, false)]
fn should_match_existing_graph_math_without_retaining_backward_state(
    #[case] bf16: bool,
    #[case] ce: bool,
    #[case] bias: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: identical real parameters and inputs for no-cache and retained native execution.
    let mut owner = engine(model(bias, 2, 1.0e-6)?)?;
    let input = binary32(&[2.0, -3.0], &[2, 1])?;
    let mse_target = binary32(&[0.1, 0.2, 0.3, 0.4], &[2, 2])?;
    let classes = Tensor::new(vec![0_u32, 1], TensorShape::new(&[2])?)?;
    let target = if ce {
        GraphTarget::SoftmaxCrossEntropy(classes.view()?)
    } else {
        GraphTarget::MeanSquaredError(mse_target.view()?)
    };
    let loss = if ce {
        LossIdentity::SoftmaxCrossEntropy
    } else {
        LossIdentity::MeanSquaredError
    };
    let workload = WorkloadConfiguration::new(2, Some(loss))?;
    let profile = if bf16 {
        EducationalExecutionProfile::BFloat16Conformance
    } else {
        EducationalExecutionProfile::Binary32Diagnostic
    };
    // When: no-cache prediction and optional loss execute through the shared native graph blocks.
    let prediction = predict(&owner, workload, &input.view()?, Some(&target), profile)?;
    let without_loss = predict(
        &owner,
        WorkloadConfiguration::new(2, None)?,
        &input.view()?,
        None,
        profile,
    )?;
    // Then: neither result retains engine backward authority, and all stored values match the retained route.
    assert!(owner.activation_cache.is_none());
    assert!(owner.forward_state.is_none());
    assert!(without_loss.loss().is_none());
    assert_eq!(words(prediction.output()?)?, words(without_loss.output()?)?);
    let retained = forward(&mut owner, workload, &input.view()?, "parity", profile)?;
    assert_eq!(words(prediction.output()?)?, words(retained.output()?)?);
    let reverse = backward(&mut owner, &retained, &target, "parity")?;
    assert_eq!(
        prediction.loss().ok_or("loss")?.values()[0].to_bits(),
        reverse.loss().values()[0].to_bits()
    );
    Ok(())
}

#[test]
fn should_preserve_existing_cache_authority_when_prediction_runs() -> Result<(), Box<dyn Error>> {
    // Given: an outstanding valid backward authority and a separate output-only invocation.
    let mut owner = engine(model(true, 1, 1.0e-6)?)?;
    let input = binary32(&[2.0], &[1, 1])?;
    let target = binary32(&[0.5], &[1, 1])?;
    let workload = WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?;
    let profile = EducationalExecutionProfile::Binary32Diagnostic;
    let retained = forward(&mut owner, workload, &input.view()?, "retained", profile)?;
    let cache = owner.activation_cache().map(std::ptr::from_ref);
    // When: prediction borrows the engine without recording or replacing activation authority.
    let prediction = predict(
        &owner,
        workload,
        &input.view()?,
        Some(&GraphTarget::MeanSquaredError(target.view()?)),
        profile,
    )?;
    // Then: the exact original authority is still usable and prediction loss agrees.
    assert_eq!(owner.activation_cache().map(std::ptr::from_ref), cache);
    let reverse = backward(
        &mut owner,
        &retained,
        &GraphTarget::MeanSquaredError(target.view()?),
        "retained",
    )?;
    assert_eq!(
        prediction.loss().ok_or("loss")?.values()[0].to_bits(),
        reverse.loss().values()[0].to_bits()
    );
    Ok(())
}

#[test]
fn should_capture_bare_parameters_as_graph_only_fingerprint_authority() -> Result<(), Box<dyn Error>>
{
    // Given: valid parameter bytes whose native checkpoint carries a distinct transaction generation.
    let model = model(true, 1, 1.0e-6)?;
    let mut owner = engine(model)?;
    let values = owner
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.values().to_vec())
        .collect();
    super::ParameterUpdate::prepare(
        &owner,
        super::ParameterGenerationId::parse("a".repeat(64))?,
        values,
    )?
    .adopt(&mut owner)?;
    let checkpoint = super::dump_state(&owner, &model)?;
    // When: the bare parameter artifact is captured without any producer/complete-state authority.
    let captured = super::capture_parameters(
        &model,
        checkpoint.bytes(),
        checkpoint.artifact().byte_count(),
        checkpoint.artifact().sha256(),
    )?;
    // Then: graph-only fingerprint identity is explicit; no later training generation is fabricated.
    assert_eq!(
        captured.parameter_generation_id(),
        checkpoint.artifact().parameter_fingerprint_sha256()
    );
    assert_ne!(
        captured.parameter_generation_id(),
        owner.parameter_generation_id()
    );
    assert_eq!(
        super::dump_state(&captured, &model)?.bytes(),
        checkpoint.bytes()
    );
    Ok(())
}

#[rstest]
#[case::input_nan(false, f32::NAN, 0.5)]
#[case::target_nan(false, 2.0, f32::NAN)]
#[case::fp32_intermediate_overflow(false, f32::MAX, 0.5)]
#[case::bf16_store_overflow(true, f32::MAX, 0.5)]
fn should_return_native_numerical_refusal_without_cache_when_prediction_is_nonfinite(
    #[case] bf16: bool,
    #[case] input_value: f32,
    #[case] target_value: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: direct native inputs with a nonfinite source or an arithmetic/store overflow.
    let owner = engine(model(true, 1, 1.0e-6)?)?;
    let input = binary32(&[input_value], &[1, 1])?;
    let target = binary32(&[target_value], &[1, 1])?;
    let workload = WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?;
    let profile = if bf16 {
        EducationalExecutionProfile::BFloat16Conformance
    } else {
        EducationalExecutionProfile::Binary32Diagnostic
    };
    // When: the no-retention native operation executes independently of the process adapter.
    let observed = predict(
        &owner,
        workload,
        &input.view()?,
        Some(&GraphTarget::MeanSquaredError(target.view()?)),
        profile,
    );
    // Then: the exact numerical variant survives and neither backward authority nor a result exists.
    assert!(matches!(
        observed,
        Err(super::GraphExecutionError::Operator(
            crate::kernels::OperatorError::NonFiniteValue
        ))
    ));
    assert!(owner.activation_cache.is_none());
    assert!(owner.forward_state.is_none());
    Ok(())
}

#[test]
fn should_distinguish_native_parameter_numerical_and_container_failures()
-> Result<(), Box<dyn Error>> {
    // Given: a canonical parameter container containing infinity with an otherwise correct inventory.
    use kamerton_cryptography::sha256_hex;
    use kamerton_tensorpack::{
        TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    };
    let model = model(true, 1, 1.0e-6)?;
    let checkpoint = super::dump_state(&engine(model)?, &model)?;
    let bytes = checkpoint.bytes();
    let mut records = decode_tensorpack(
        bytes,
        checkpoint.artifact().sha256(),
        TensorPackResourceBudget::new(bytes.len() as u64, bytes.len() as u32, bytes.len() as u64),
    )?;
    let record = records.pop().ok_or("record")?;
    records.push(TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        f32::INFINITY.to_le_bytes().to_vec(),
    )?);
    let bytes = encode_tensorpack(records)?;
    // When: direct capture receives authenticated nonfinite state or the same bytes with a wrong digest.
    let numerical =
        super::capture_parameters(&model, &bytes, bytes.len() as u64, &sha256_hex(&bytes));
    let container = super::capture_parameters(&model, &bytes, bytes.len() as u64, &"0".repeat(64));
    // Then: nonfinite materialization is not collapsed into the codec/authentication variant.
    assert!(matches!(
        numerical,
        Err(super::EngineStateError::ParameterMaterialization(
            super::ParameterInitializationError::NonFiniteValue
        ))
    ));
    assert!(matches!(
        container,
        Err(super::EngineStateError::TensorPack(_))
    ));
    Ok(())
}

pub(super) fn words(view: GraphOutputView<'_>) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut words = Vec::new();
    match view {
        GraphOutputView::Binary32(view) => {
            for row in 0..view.shape().dimensions()[0] {
                for column in 0..view.shape().dimensions()[1] {
                    words.push(view.value_at(&[row, column])?.to_bits());
                }
            }
        }
        GraphOutputView::BFloat16(view) => {
            for row in 0..view.shape().dimensions()[0] {
                for column in 0..view.shape().dimensions()[1] {
                    words.push(u32::from(view.value_at(&[row, column])?.to_bits()));
                }
            }
        }
    }
    Ok(words)
}
