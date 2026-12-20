//! Behavior tests for stable softmax-cross-entropy forward evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{ElementDataType, TensorView};
use crate::engine::ActivationCache;

use super::super::kernel_test_support::{
    ViewFixtureKind, bfloat16, binary32, invocation, rank_one_unsigned32_view_fixture,
    rank_two_view_fixture, unsigned32,
};
use super::super::{
    EducationalExecutionProfile, OperatorError, SoftmaxCrossEntropyForwardResult,
    softmax_cross_entropy_forward,
};

const BATCH_IDENTITY: &str = "batch-0001";
const INVOCATION_IDENTITY: &str = "loss.softmax-cross-entropy";
const BINARY32_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::Binary32Diagnostic;
const BFLOAT16_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::BFloat16Conformance;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SoftmaxForwardInputRole {
    Logits,
    ClassIndex,
}

#[derive(Clone, Copy, Debug)]
enum InvalidSoftmaxForwardInput {
    LogitsRank,
    ClassIndexRank,
    BatchDimension,
    ClassIndexRange,
    ExecutionProfile,
}

fn evaluate_binary32(
    activation_cache: &mut ActivationCache,
    generation_id: &str,
    logits: &TensorView<'_, f32>,
    class_index: &TensorView<'_, u32>,
    execution_profile: EducationalExecutionProfile,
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
        execution_profile,
    )
}

fn binary32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn assert_within_ulp(label: &str, actual: f32, expected: f32, max_ulp: u32) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label} must be finite (observed {actual:?}, reference {expected:?})"
    );
    assert_eq!(
        actual.is_sign_positive(),
        expected.is_sign_positive(),
        "{label} sign mismatch (observed {:#010x}, reference {:#010x})",
        actual.to_bits(),
        expected.to_bits()
    );
    assert!(
        actual.to_bits().abs_diff(expected.to_bits()) <= max_ulp,
        "{label} {:#010x} exceeded {max_ulp} ULP from binary64 reference {:#010x}",
        actual.to_bits(),
        expected.to_bits()
    );
}

// Derived binary32 ULP bounds for the 2x2 fixture `[[2.0, 0.0], [-1.0, 3.0]]` with targets `[0, 1]`.
//
// Elementary-function input model: glibc 2.39 x86_64 `libm-test-ulps` lists known maximum errors
// (observed test maxima, not mathematical guarantees) of 1 ULP for `float exp` and 1 ULP for
// `float log1p` under round-to-nearest-even. Each primitive `expf`/`log1pf` call is modeled as
// landing within +/-1 binary32 ULP of the nearest binary32 value at its actual input, with ordinary
// binary32 addition, division, and halving rounded to nearest, ties to even.
//
// Exact shifts are `-2.0` (row 0) and `-4.0` (row 1); each target sits at its row maximum (delta 0).
// - Row 0: `expf(-2.0)` in `0x3e0a9554..=0x3e0a9556`, `d0 = RN32(1.0 + e0)` in `{0x3f9152aa,
//   0x3f9152ab}`, giving `(1/d0, e0/d0)` offsets `(+1,-1)`, `(-1,0)`, `(-1,+1)` and `log1pf(e0)` in
//   `0x3e01f969..=0x3e01f96c`.
// - Row 1: `expf(-4.0)` in `0x3c960aad..=0x3c960aaf`, `d1 = RN32(1.0 + e1) = 0x3f82582b`, giving
//   `(e1/d1, 1/d1)` offsets `(-1,0)`, `(0,0)`, `(+1,0)` and `log1pf(e1)` in `0x3c94af27..=0x3c94af2b`.
//
// Across all 3^4 = 81 primitive combinations:
// - Mean loss `RN32(row0_loss + row1_loss) / 2.0` spans `0x3d948f4e..=0x3d948f51`, i.e. `-2..=+1`
//   ULP from the binary64 reference `0x3d948f50` -> symmetric bound `2` ULP.
// - Per-element probability distances in storage order have maxima `[1, 1, 1, 0]` ULP -> case
//   bound `1` ULP.
const KNOWN_NONUNIFORM_LOSS_MAX_ULP: u32 = 2;
const KNOWN_NONUNIFORM_PROBABILITY_MAX_ULP: u32 = 1;

fn assert_known_nonuniform_result(result: &SoftmaxCrossEntropyForwardResult) {
    let first_row = binary64_softmax_reference(&[2.0, 0.0], 0);
    let second_row = binary64_softmax_reference(&[-1.0, 3.0], 1);
    let expected_loss =
        ((first_row.expected_loss_binary64 + second_row.expected_loss_binary64) / 2.0) as f32;
    let expected_probabilities: Vec<f32> = first_row
        .expected_probabilities
        .into_iter()
        .chain(second_row.expected_probabilities)
        .collect();

    let observed_loss = result.loss().values();
    let observed_probabilities = result.softmax_probability().values();
    assert_eq!(result.loss().shape().dimensions(), &[]);
    assert_eq!(observed_loss.len(), 1);
    assert_eq!(result.softmax_probability().shape().dimensions(), &[2, 2]);
    assert_eq!(observed_probabilities.len(), expected_probabilities.len());
    assert_within_ulp(
        "loss",
        observed_loss[0],
        expected_loss,
        KNOWN_NONUNIFORM_LOSS_MAX_ULP,
    );
    for (index, (&actual, &expected)) in observed_probabilities
        .iter()
        .zip(&expected_probabilities)
        .enumerate()
    {
        assert_within_ulp(
            &format!("probability[{index}]"),
            actual,
            expected,
            KNOWN_NONUNIFORM_PROBABILITY_MAX_ULP,
        );
    }
}

#[rstest]
#[case::logits_contiguous(SoftmaxForwardInputRole::Logits, ViewFixtureKind::Contiguous)]
#[case::logits_transposed(SoftmaxForwardInputRole::Logits, ViewFixtureKind::Transposed)]
#[case::logits_offset(SoftmaxForwardInputRole::Logits, ViewFixtureKind::Offset)]
#[case::logits_strided(SoftmaxForwardInputRole::Logits, ViewFixtureKind::Strided)]
#[case::class_index_contiguous(SoftmaxForwardInputRole::ClassIndex, ViewFixtureKind::Contiguous)]
#[case::class_index_offset(SoftmaxForwardInputRole::ClassIndex, ViewFixtureKind::Offset)]
#[case::class_index_strided(SoftmaxForwardInputRole::ClassIndex, ViewFixtureKind::Strided)]
fn should_preserve_results_when_each_view_class_occupies_each_input_role(
    #[case] targeted_role: SoftmaxForwardInputRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: baseline inputs and one logically equal input using the targeted admitted view class.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let baseline_logits =
        rank_two_view_fixture(&[2.0, 0.0, -1.0, 3.0], [2, 2], ViewFixtureKind::Contiguous)?;
    let baseline_class_index =
        rank_one_unsigned32_view_fixture(&[0, 1], ViewFixtureKind::Contiguous)?;
    let logits = rank_two_view_fixture(
        &[2.0, 0.0, -1.0, 3.0],
        [2, 2],
        selected(SoftmaxForwardInputRole::Logits),
    )?;
    let class_index =
        rank_one_unsigned32_view_fixture(&[0, 1], selected(SoftmaxForwardInputRole::ClassIndex))?;
    let baseline_logits_view = baseline_logits.view()?;
    let baseline_class_index_view = baseline_class_index.view()?;
    let logits_view = logits.view()?;
    let class_index_view = class_index.view()?;
    let mut baseline_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let baseline_generation_id = baseline_cache.parameter_generation_id().to_owned();
    let mut observed_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let observed_generation_id = observed_cache.parameter_generation_id().to_owned();

    // When: baseline and selected views traverse the same row-major softmax computation.
    let baseline = evaluate_binary32(
        &mut baseline_cache,
        &baseline_generation_id,
        &baseline_logits_view,
        &baseline_class_index_view,
        BINARY32_PROFILE,
    )?;
    let observed = evaluate_binary32(
        &mut observed_cache,
        &observed_generation_id,
        &logits_view,
        &class_index_view,
        BINARY32_PROFILE,
    )?;

    // Then: loss and probabilities remain bit-identical and outputs own fresh storage.
    assert_known_nonuniform_result(&baseline);
    assert_eq!(
        binary32_bits(observed.loss().values()),
        binary32_bits(baseline.loss().values())
    );
    assert_eq!(
        binary32_bits(observed.softmax_probability().values()),
        binary32_bits(baseline.softmax_probability().values())
    );
    assert_ne!(
        observed.softmax_probability().view()?.storage_identity(),
        logits_view.storage_identity()
    );
    let observed_view_class = if targeted_role == SoftmaxForwardInputRole::Logits {
        logits_view.view_class()
    } else {
        class_index_view.view_class()
    };
    let expected_view_class = if targeted_role == SoftmaxForwardInputRole::Logits {
        logits.expected_class()
    } else {
        class_index.expected_class()
    };
    assert_eq!(observed_view_class, expected_view_class);
    Ok(())
}

#[test]
fn should_remain_finite_when_unshifted_exponentials_would_overflow() -> Result<(), Box<dyn Error>> {
    // Given: one row of maximum finite logits that would overflow direct exponentiation.
    let logits = binary32(&[f32::MAX, f32::MAX], &[1, 2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: the row maximum is subtracted before each exponential.
    let observed = evaluate_binary32(
        &mut activation_cache,
        &generation_id,
        &logits.view()?,
        &class_index.view()?,
        BINARY32_PROFILE,
    )?;

    // Then: two exact one-half probabilities and finite log-two loss are published.
    assert_eq!(observed.softmax_probability().values(), &[0.5, 0.5]);
    assert_eq!(observed.loss().values(), &[2.0_f32.ln()]);
    assert_eq!(observed.loss().shape().dimensions(), &[]);
    Ok(())
}

#[rstest]
#[case::uniform([0.0, 0.0], [0x3f00_0000, 0x3f00_0000], 2.0_f32.ln())]
#[case::nonuniform([0.0, -0.375], [0x3f17_b900, 0x3ed0_8e02], f32::from_bits(0x3f05_eb68))]
fn should_keep_exact_loss_and_binary32_statistics_when_bfloat16_logits_are_evaluated(
    #[case] logit_values: [f32; 2],
    #[case] expected_probability: [u32; 2],
    #[case] expected_loss: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: uniform and nonuniform BF16 logits with independent GRAPH-001 FP32 answers.
    // For -3/8, rounded exp is 0x3f2ff231 and the ascending sum is 0x3fd7f918;
    // their FP32 division and logarithm give the exact words above, without a BF16 store.
    let logits = bfloat16(&logit_values, &[1, 2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: the bfloat16 conformance route evaluates softmax cross entropy.
    let observed = softmax_cross_entropy_forward(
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

    // Then: the actual FP32 stores retain the exact probability and unchanged loss arithmetic.
    assert_eq!(
        observed.softmax_probability().element_data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(
        binary32_bits(observed.softmax_probability().values()),
        expected_probability
    );
    assert_eq!(
        observed.loss().element_data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(observed.loss().values(), &[expected_loss]);
    Ok(())
}

fn observe_invalid_forward_input(
    invalid_input: InvalidSoftmaxForwardInput,
) -> Result<Option<OperatorError>, Box<dyn Error>> {
    let logits = binary32(&[1.0, 2.0], &[1, 2])?;
    let logits_rank_one = binary32(&[1.0, 2.0], &[2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let class_index_rank_two = unsigned32(&[0], &[1, 1])?;
    let class_index_wrong_batch = unsigned32(&[0, 1], &[2])?;
    let class_index_out_of_range = unsigned32(&[2], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    let observed = match invalid_input {
        InvalidSoftmaxForwardInput::LogitsRank => evaluate_binary32(
            &mut activation_cache,
            &generation_id,
            &logits_rank_one.view()?,
            &class_index.view()?,
            BINARY32_PROFILE,
        ),
        InvalidSoftmaxForwardInput::ClassIndexRank => evaluate_binary32(
            &mut activation_cache,
            &generation_id,
            &logits.view()?,
            &class_index_rank_two.view()?,
            BINARY32_PROFILE,
        ),
        InvalidSoftmaxForwardInput::BatchDimension => evaluate_binary32(
            &mut activation_cache,
            &generation_id,
            &logits.view()?,
            &class_index_wrong_batch.view()?,
            BINARY32_PROFILE,
        ),
        InvalidSoftmaxForwardInput::ClassIndexRange => evaluate_binary32(
            &mut activation_cache,
            &generation_id,
            &logits.view()?,
            &class_index_out_of_range.view()?,
            BINARY32_PROFILE,
        ),
        InvalidSoftmaxForwardInput::ExecutionProfile => evaluate_binary32(
            &mut activation_cache,
            &generation_id,
            &logits.view()?,
            &class_index.view()?,
            BFLOAT16_PROFILE,
        ),
    };
    Ok(observed.err())
}

#[rstest]
#[case::logits_rank(InvalidSoftmaxForwardInput::LogitsRank, OperatorError::RankMismatch)]
#[case::class_index_rank(
    InvalidSoftmaxForwardInput::ClassIndexRank,
    OperatorError::RankMismatch
)]
#[case::batch_dimension(
    InvalidSoftmaxForwardInput::BatchDimension,
    OperatorError::DimensionMismatch
)]
#[case::class_index_range(
    InvalidSoftmaxForwardInput::ClassIndexRange,
    OperatorError::ClassIndexOutOfRange
)]
#[case::execution_profile(
    InvalidSoftmaxForwardInput::ExecutionProfile,
    OperatorError::UnsupportedViewOrDType
)]
fn should_return_exact_refusal_when_forward_input_contract_is_invalid(
    #[case] invalid_input: InvalidSoftmaxForwardInput,
    #[case] expected_error: OperatorError,
) -> Result<(), Box<dyn Error>> {
    // Given: one isolated malformed shape, class value, or resolved dtype profile.

    // When: forward admission evaluates that single malformed input.
    let observed_error = observe_invalid_forward_input(invalid_input)?;

    // Then: the exact ARCH-001 refusal identity is returned.
    assert_eq!(observed_error, Some(expected_error));
    Ok(())
}

#[test]
fn should_leave_cache_unchanged_when_forward_arithmetic_is_nonfinite() -> Result<(), Box<dyn Error>>
{
    // Given: one nonfinite row followed by a finite row at the same invocation identity.
    let invalid_logits = binary32(&[0.0, f32::INFINITY], &[1, 2])?;
    let valid_logits = binary32(&[0.0, 0.0], &[1, 2])?;
    let class_index = unsigned32(&[0], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: forward evaluation refuses the nonfinite input.
    let invalid = evaluate_binary32(
        &mut activation_cache,
        &generation_id,
        &invalid_logits.view()?,
        &class_index.view()?,
        BINARY32_PROFILE,
    );

    // Then: no cache record is committed, so the valid invocation can still succeed.
    assert_eq!(invalid.err(), Some(OperatorError::NonFiniteValue));
    let valid = evaluate_binary32(
        &mut activation_cache,
        &generation_id,
        &valid_logits.view()?,
        &class_index.view()?,
        BINARY32_PROFILE,
    )?;
    assert_eq!(valid.softmax_probability().values(), &[0.5, 0.5]);
    Ok(())
}

struct SoftmaxBinary64Reference {
    expected_loss_binary64: f64,
    expected_loss: f32,
    expected_probabilities: Vec<f32>,
}

enum MultiColumnRowInvariant {
    StrictlyPositiveWithSubUnityMaximum {
        maximum_column: usize,
    },
    ExactHalfAtTiedMaxima {
        first_column: usize,
        second_column: usize,
    },
}

fn binary64_softmax_reference(logit_values: &[f32], target_class: u32) -> SoftmaxBinary64Reference {
    let row_maximum = logit_values
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut non_maximum_sum = 0.0_f64;
    let mut skipped_maximum = false;
    let mut exponentials = Vec::with_capacity(logit_values.len());
    for &logit in logit_values {
        let value = f64::from(logit);
        if !skipped_maximum && value == row_maximum {
            skipped_maximum = true;
            exponentials.push(1.0_f64);
        } else {
            let shifted = (value - row_maximum).exp();
            exponentials.push(shifted);
            non_maximum_sum += shifted;
        }
    }
    let denominator = 1.0_f64 + non_maximum_sum;
    let target_logit = f64::from(logit_values[target_class as usize]);
    let expected_loss_binary64 = non_maximum_sum.ln_1p() + (row_maximum - target_logit);
    let expected_loss = expected_loss_binary64 as f32;
    let expected_probabilities = exponentials
        .into_iter()
        .map(|value| (value / denominator) as f32)
        .collect();
    SoftmaxBinary64Reference {
        expected_loss_binary64,
        expected_loss,
        expected_probabilities,
    }
}

#[rstest]
#[case::four_column_middle_maximum(
    &[-17.5_f32, -17.5, 0.0, -17.5],
    2,
    1,
    1,
    MultiColumnRowInvariant::StrictlyPositiveWithSubUnityMaximum { maximum_column: 2 }
)]
#[case::three_column_tied_maximum(
    &[0.0_f32, -17.5, 0.0],
    0,
    0,
    1,
    MultiColumnRowInvariant::ExactHalfAtTiedMaxima { first_column: 0, second_column: 2 }
)]
fn should_match_binary64_softmax_within_stated_ulp_and_denominator_order_on_multi_column_rows(
    #[case] logit_values: &[f32],
    #[case] target_class: u32,
    #[case] max_loss_ulp: u32,
    #[case] max_probability_ulp: u32,
    #[case] row_invariant: MultiColumnRowInvariant,
) -> Result<(), Box<dyn Error>> {
    // Given: multi-column rows checked against an independent binary64 reference with explicit
    // ULP bounds, exercising the `1.0 + non_maximum_sum` denominator order, `ln_1p` loss, and
    // tied-maximum handling.
    let reference = binary64_softmax_reference(logit_values, target_class);
    let logits = binary32(logit_values, &[1, logit_values.len() as u64])?;
    let class_index = unsigned32(&[target_class], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: row-stabilized binary32 softmax cross entropy evaluates the multi-column row.
    let observed = evaluate_binary32(
        &mut activation_cache,
        &generation_id,
        &logits.view()?,
        &class_index.view()?,
        BINARY32_PROFILE,
    )?;

    // Then: outputs stay within the stated ULP bounds of binary64 and satisfy each row invariant.
    let observed_loss = observed.loss().values()[0];
    let observed_probabilities = observed.softmax_probability().values();
    assert_within_ulp("loss", observed_loss, reference.expected_loss, max_loss_ulp);
    for (index, (&actual, &expected)) in observed_probabilities
        .iter()
        .zip(&reference.expected_probabilities)
        .enumerate()
    {
        assert_within_ulp(
            &format!("probability[{index}]"),
            actual,
            expected,
            max_probability_ulp,
        );
    }
    match row_invariant {
        MultiColumnRowInvariant::StrictlyPositiveWithSubUnityMaximum { maximum_column } => {
            assert!(observed_probabilities[maximum_column] < 1.0_f32);
            assert!(observed_loss > 0.0_f32);
        }
        MultiColumnRowInvariant::ExactHalfAtTiedMaxima {
            first_column,
            second_column,
        } => {
            assert_eq!(observed_probabilities[first_column], 0.5_f32);
            assert_eq!(observed_probabilities[second_column], 0.5_f32);
        }
    }
    Ok(())
}
