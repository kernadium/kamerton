//! Behavior tests for softmax-cross-entropy reverse evaluation and cache authentication.

use std::error::Error;

use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use crate::data_type::{ElementDataType, NormalizedLayoutTransform, Tensor};
use crate::engine::ActivationCache;

use super::super::kernel_test_support::{
    bfloat16, binary32, invocation, retained_bfloat16_bits, unsigned32,
};
use super::super::{
    EducationalExecutionProfile, OperatorError, SoftmaxCrossEntropyForwardResult,
    softmax_cross_entropy_backward, softmax_cross_entropy_forward,
};

const BATCH_IDENTITY: &str = "batch-0001";
const INVOCATION_IDENTITY: &str = "loss.softmax-cross-entropy";
const BINARY32_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::Binary32Diagnostic;
const BFLOAT16_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::BFloat16Conformance;

#[derive(Clone, Copy, Debug)]
enum InvalidSoftmaxBackwardInput {
    ProbabilityRank,
    ClassIndexRank,
    BatchDimension,
    ClassIndexRange,
    LossGradientRank,
    NonFiniteLossGradient,
    ExecutionProfile,
}

fn record_binary32_forward(
    activation_cache: &mut ActivationCache,
    generation_id: &str,
    logits: &crate::data_type::TensorView<'_, f32>,
    class_index: &crate::data_type::TensorView<'_, u32>,
) -> Result<SoftmaxCrossEntropyForwardResult, OperatorError> {
    softmax_cross_entropy_forward(
        logits,
        class_index,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    )
}

fn candidate_class_index(
    invalid_input: InvalidSoftmaxBackwardInput,
) -> Result<Tensor<u32>, Box<dyn Error>> {
    match invalid_input {
        InvalidSoftmaxBackwardInput::ClassIndexRank => Ok(unsigned32(&[0], &[1, 1])?),
        InvalidSoftmaxBackwardInput::BatchDimension => Ok(unsigned32(&[0, 1], &[2])?),
        InvalidSoftmaxBackwardInput::ClassIndexRange => Ok(unsigned32(&[2], &[1])?),
        _ => Ok(unsigned32(&[0], &[1])?),
    }
}

fn candidate_loss_gradient(
    invalid_input: InvalidSoftmaxBackwardInput,
) -> Result<Tensor<f32>, Box<dyn Error>> {
    match invalid_input {
        InvalidSoftmaxBackwardInput::LossGradientRank => Ok(binary32(&[1.0], &[1])?),
        InvalidSoftmaxBackwardInput::NonFiniteLossGradient => Ok(binary32(&[f32::INFINITY], &[])?),
        _ => Ok(binary32(&[1.0], &[])?),
    }
}

#[test]
fn should_apply_complete_derivative_when_loss_gradient_is_nonunit() -> Result<(), Box<dyn Error>> {
    // Given: two equal-logit rows, opposite selected classes, and upstream gradient two.
    let logits = binary32(&[0.0, 0.0, 0.0, 0.0], &[2, 2])?;
    let class_index = unsigned32(&[0, 1], &[2])?;
    let loss_gradient = binary32(&[2.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let forward = record_binary32_forward(
        &mut activation_cache,
        &generation_id,
        &logits.view()?,
        &class_index.view()?,
    )?;

    // When: backward applies one-hot subtraction, batch division, and upstream scaling.
    let observed = softmax_cross_entropy_backward(
        &forward.softmax_probability().view()?,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    )?;

    // Then: each probability uses denominator two and the upstream factor exactly once.
    assert_eq!(observed.values(), &[-0.5, 0.5, 0.5, -0.5]);
    assert_ne!(
        observed.view()?.storage_identity(),
        forward.softmax_probability().view()?.storage_identity()
    );
    Ok(())
}

#[rstest]
#[case::uniform([0.0, 0.0], [0xBF00, 0x3F00])]
#[case::nonuniform_probability([0.0, -0.375], [0xBED1, 0x3ED1])]
fn should_store_logits_gradient_as_bfloat16_when_bfloat16_profile_is_resolved(
    #[case] logits_values: [f32; 2],
    #[case] expected: [u16; 2],
) -> Result<(), Box<dyn Error>> {
    // Given: BF16 logits including a non-half probability discriminator, class zero and unit seed.
    let logits = bfloat16(&logits_values, &[1, 2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let loss_gradient = binary32(&[1.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let forward = softmax_cross_entropy_forward(
        &logits.view()?,
        &class_index.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BFLOAT16_PROFILE,
    )?;

    // When: backward rounds the computed gradient at the activation boundary.
    let observed = softmax_cross_entropy_backward(
        &forward.softmax_probability().view()?,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BFLOAT16_PROFILE,
    )?;

    // Then: the retained statistic stays fp32; only the final derivative has BF16 encoding.
    assert_eq!(
        forward.softmax_probability().element_data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(observed.element_data_type(), ElementDataType::BFloat16);
    assert_eq!(retained_bfloat16_bits(&observed), expected);
    Ok(())
}

#[test]
fn should_consume_exact_probability_once_when_cache_authentication_is_checked()
-> Result<(), Box<dyn Error>> {
    // Given: one cached probability, an equal-valued allocation, and a valid reverse request.
    let logits = binary32(&[0.0, 0.0], &[1, 2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let loss_gradient = binary32(&[1.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let forward = record_binary32_forward(
        &mut activation_cache,
        &generation_id,
        &logits.view()?,
        &class_index.view()?,
    )?;
    let substitute_probability = Tensor::new(
        forward.softmax_probability().values().to_vec(),
        forward.softmax_probability().shape().clone(),
    )?;

    // When: a substitute, the exact probability, and then the consumed probability are presented.
    let substitute = softmax_cross_entropy_backward::<f32, _>(
        &substitute_probability.view()?,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    );
    let exact = softmax_cross_entropy_backward::<f32, _>(
        &forward.softmax_probability().view()?,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    )?;
    let repeated = softmax_cross_entropy_backward::<f32, _>(
        &forward.softmax_probability().view()?,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    );

    // Then: mismatch preserves the entry, exact identity succeeds, and reuse is refused.
    assert_eq!(substitute.err(), Some(OperatorError::StaleOrMissingCache));
    assert_eq!(exact.values(), &[-0.5, 0.5]);
    assert_eq!(repeated.err(), Some(OperatorError::StaleOrMissingCache));
    Ok(())
}

fn observe_invalid_backward_input(
    invalid_input: InvalidSoftmaxBackwardInput,
) -> Result<(Option<OperatorError>, bool), Box<dyn Error>> {
    let logits = binary32(&[0.0, 0.0], &[1, 2])?;
    let valid_class_index = unsigned32(&[0], &[1])?;
    let class_index = candidate_class_index(invalid_input)?;
    let valid_loss_gradient = binary32(&[1.0], &[])?;
    let loss_gradient = candidate_loss_gradient(invalid_input)?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let forward = record_binary32_forward(
        &mut activation_cache,
        &generation_id,
        &logits.view()?,
        &valid_class_index.view()?,
    )?;
    let probability_rank_one = forward.softmax_probability().admit_view(
        TensorShape::new(&[2])?,
        &[1],
        0,
        &[0],
        NormalizedLayoutTransform::identity(1)?,
    )?;
    let probability = forward.softmax_probability().view()?;
    let candidate_probability =
        if matches!(invalid_input, InvalidSoftmaxBackwardInput::ProbabilityRank) {
            &probability_rank_one
        } else {
            &probability
        };
    let profile = if matches!(invalid_input, InvalidSoftmaxBackwardInput::ExecutionProfile) {
        BFLOAT16_PROFILE
    } else {
        BINARY32_PROFILE
    };
    let invalid = softmax_cross_entropy_backward::<f32, _>(
        candidate_probability,
        &class_index.view()?,
        &loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        profile,
    );
    let retry = softmax_cross_entropy_backward::<f32, _>(
        &probability,
        &valid_class_index.view()?,
        &valid_loss_gradient.view()?,
        invocation(
            &mut activation_cache,
            &generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        BINARY32_PROFILE,
    );
    Ok((invalid.err(), retry.is_ok()))
}

#[rstest]
#[case::probability_rank(
    InvalidSoftmaxBackwardInput::ProbabilityRank,
    OperatorError::RankMismatch
)]
#[case::class_index_rank(
    InvalidSoftmaxBackwardInput::ClassIndexRank,
    OperatorError::RankMismatch
)]
#[case::batch_dimension(
    InvalidSoftmaxBackwardInput::BatchDimension,
    OperatorError::DimensionMismatch
)]
#[case::class_index_range(
    InvalidSoftmaxBackwardInput::ClassIndexRange,
    OperatorError::ClassIndexOutOfRange
)]
#[case::loss_gradient_rank(
    InvalidSoftmaxBackwardInput::LossGradientRank,
    OperatorError::RankMismatch
)]
#[case::nonfinite_loss_gradient(
    InvalidSoftmaxBackwardInput::NonFiniteLossGradient,
    OperatorError::NonFiniteValue
)]
#[case::execution_profile(
    InvalidSoftmaxBackwardInput::ExecutionProfile,
    OperatorError::UnsupportedViewOrDType
)]
fn should_preserve_cache_when_backward_input_contract_is_invalid(
    #[case] invalid_input: InvalidSoftmaxBackwardInput,
    #[case] expected_error: OperatorError,
) -> Result<(), Box<dyn Error>> {
    // Given: one valid retained forward entry and one isolated malformed reverse input.

    // When: the malformed input is followed by the exact valid reverse request.
    let (observed_error, retry_succeeded) = observe_invalid_backward_input(invalid_input)?;

    // Then: the exact refusal is returned without consuming the retained probability.
    assert_eq!(observed_error, Some(expected_error));
    assert!(retry_succeeded);
    Ok(())
}
