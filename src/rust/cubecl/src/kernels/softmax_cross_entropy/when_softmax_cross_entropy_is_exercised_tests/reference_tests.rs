//! Independent exact outcome sets for the bounded tiny fp32 softmax fixtures.

use super::super::{
    SoftmaxCrossEntropyBackwardResult, SoftmaxCrossEntropyForwardResult, TensorShape,
};

#[derive(Clone, Copy)]
pub(super) struct SoftmaxCrossEntropyReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) dimensions: [u64; 2],
    pub(super) logits: &'case [f32],
    pub(super) class_index: &'case [u32],
    pub(super) loss_gradient: f32,
}

#[derive(Clone, Debug)]
pub(super) struct SoftmaxCrossEntropyReferenceResult {
    loss: f32,
    softmax_probability: Vec<f32>,
    logits_gradient: Vec<f32>,
}

struct ScalarRowOutcome {
    loss: f32,
    probability: Vec<f32>,
}

pub(super) fn scalar_outcomes(
    case: SoftmaxCrossEntropyReferenceCase<'_>,
) -> Result<Vec<SoftmaxCrossEntropyReferenceResult>, &'static str> {
    let batch_size = case.dimensions[0] as usize;
    let output_width = case.dimensions[1] as usize;
    assert!(
        (1..=2).contains(&batch_size),
        "tiny reference is bounded to two rows"
    );
    assert!(
        (1..=3).contains(&output_width),
        "tiny reference is bounded to three terms"
    );
    let mut rows = Vec::with_capacity(batch_size);
    for batch_index in 0..batch_size {
        let row_start = batch_index * output_width;
        let row_end = row_start + output_width;
        let logits_row = &case.logits[row_start..row_end];
        rows.push(row_outcomes(
            logits_row,
            case.class_index[batch_index] as usize,
        )?);
    }
    let mut outcomes = Vec::new();
    for first_row in &rows[0] {
        if batch_size == 1 {
            outcomes.push(combine_rows(case, &[first_row]));
        } else {
            for second_row in &rows[1] {
                outcomes.push(combine_rows(case, &[first_row, second_row]));
            }
        }
    }
    Ok(outcomes)
}

fn row_outcomes(logits: &[f32], selected: usize) -> Result<Vec<ScalarRowOutcome>, &'static str> {
    let mut row_maximum = logits[0];
    for logit in logits.iter().skip(1) {
        row_maximum = row_maximum.max(*logit);
    }
    let first_maximum_index = logits
        .iter()
        .position(|logit| *logit - row_maximum == 0.0_f32)
        .ok_or("row maximum must appear in logits")?;
    let exponential: Vec<_> = logits
        .iter()
        .map(|logit| (*logit - row_maximum).exp())
        .collect();
    let non_maximum_sum: f32 = exponential
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (index != first_maximum_index).then_some(*value))
        .sum();
    let log_denominator = compensated_log1p_reference(non_maximum_sum);
    Ok(small_sum_outcomes(&exponential)?
        .into_iter()
        .map(|denominator| {
            let selected_logit_delta = row_maximum - logits[selected];
            ScalarRowOutcome {
                loss: log_denominator + selected_logit_delta,
                probability: exponential
                    .iter()
                    .map(|value| *value / denominator)
                    .collect(),
            }
        })
        .collect())
}

fn compensated_log1p_reference(value: f32) -> f32 {
    if value < 0.5_f32 {
        let one_plus = 1.0_f32 + value;
        let rounded_delta = one_plus - 1.0_f32;
        one_plus.ln() + (value - rounded_delta) / one_plus
    } else {
        (1.0_f32 + value).ln()
    }
}

fn small_sum_outcomes(values: &[f32]) -> Result<Vec<f32>, &'static str> {
    Ok(match values {
        [only] => vec![*only],
        [first, second] => vec![*first + *second],
        // Addition is commutative for these finite nonnegative operands. These three
        // pairings cover all parenthesizations/permutations, using each operand once.
        [first, second, third] => vec![
            (*first + *second) + *third,
            (*first + *third) + *second,
            (*second + *third) + *first,
        ],
        _ => return Err("tiny reference is bounded to one through three terms"),
    })
}

fn combine_rows(
    case: SoftmaxCrossEntropyReferenceCase<'_>,
    rows: &[&ScalarRowOutcome],
) -> SoftmaxCrossEntropyReferenceResult {
    let batch_size = rows.len();
    let output_width = case.dimensions[1] as usize;
    // At most two row losses: their sole addition has no association choice.
    let loss = rows.iter().map(|row| row.loss).sum::<f32>() / batch_size as f32;
    let softmax_probability: Vec<_> = rows
        .iter()
        .flat_map(|row| row.probability.iter().copied())
        .collect();
    let mut logits_gradient = Vec::with_capacity(case.logits.len());
    for (element_index, probability) in softmax_probability.iter().copied().enumerate() {
        let batch_index = element_index / output_width;
        let output_index = element_index % output_width;
        let selected_indicator = if output_index == case.class_index[batch_index] as usize {
            1.0_f32
        } else {
            0.0_f32
        };
        let centered_probability = probability - selected_indicator;
        let mean_gradient = centered_probability / batch_size as f32;
        logits_gradient.push(mean_gradient * case.loss_gradient);
    }
    SoftmaxCrossEntropyReferenceResult {
        loss,
        softmax_probability,
        logits_gradient,
    }
}

pub(super) fn assert_reference(
    case: SoftmaxCrossEntropyReferenceCase<'_>,
    shape: &TensorShape,
    forward: &SoftmaxCrossEntropyForwardResult,
    backward: &SoftmaxCrossEntropyBackwardResult,
    expected: &[SoftmaxCrossEntropyReferenceResult],
) {
    let actual = SoftmaxCrossEntropyReferenceResult {
        loss: forward.loss(),
        softmax_probability: forward.softmax_probability().to_vec(),
        logits_gradient: backward.logits_gradient().to_vec(),
    };
    assert!(actual.loss.is_finite());
    assert!(
        actual
            .softmax_probability
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(actual.logits_gradient.iter().all(|value| value.is_finite()));
    assert!(
        matches_outcome(&actual, expected),
        "{}: no coherent scalar outcome; actual={actual:?}; expected={expected:?}",
        case.case_id
    );
    assert_eq!(forward.logits_shape(), shape);
    assert_eq!(backward.logits_shape(), shape);
    assert!(!core::ptr::eq(forward.logits_shape(), shape));
    assert!(!core::ptr::eq(backward.logits_shape(), shape));
    assert!(!core::ptr::eq(
        forward.logits_shape(),
        backward.logits_shape()
    ));
    assert_ne!(forward.softmax_probability().as_ptr(), case.logits.as_ptr());
    assert_ne!(backward.logits_gradient().as_ptr(), case.logits.as_ptr());
    assert_ne!(
        backward.logits_gradient().as_ptr(),
        forward.softmax_probability().as_ptr()
    );
}

fn matches_outcome(
    actual: &SoftmaxCrossEntropyReferenceResult,
    outcomes: &[SoftmaxCrossEntropyReferenceResult],
) -> bool {
    outcomes.iter().any(|expected| {
        actual.loss.to_bits() == expected.loss.to_bits()
            && equal_bits(&actual.softmax_probability, &expected.softmax_probability)
            && equal_bits(&actual.logits_gradient, &expected.logits_gradient)
    })
}

fn equal_bits(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

#[test]
fn should_reject_nonmembers_and_mixed_scalar_outcomes() -> Result<(), Box<dyn std::error::Error>> {
    // Given: reference scalar outcomes for a bounded joint softmax cross entropy fixture.
    // When: validating coherent and mutated candidate outcomes against the set.
    // Then: nonmember and mixed scalar outcomes are rejected.
    let outcomes = scalar_outcomes(SoftmaxCrossEntropyReferenceCase {
        case_id: "bounded_joint_outcome_control",
        dimensions: [2, 3],
        logits: &[2.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        class_index: &[2, 0],
        loss_gradient: 0.25,
    })?;
    let first = &outcomes[0];
    assert!(matches_outcome(first, &outcomes));
    let different = outcomes
        .iter()
        .find(|candidate| {
            !equal_bits(&candidate.softmax_probability, &first.softmax_probability)
                && !equal_bits(&candidate.logits_gradient, &first.logits_gradient)
        })
        .ok_or("fixture must expose distinct coherent outcomes")?;
    assert!(matches_outcome(different, &outcomes));
    let mut nonmember = first.clone();
    nonmember.logits_gradient[0] = -nonmember.logits_gradient[0];
    assert!(!matches_outcome(&nonmember, &outcomes));
    let mixed = SoftmaxCrossEntropyReferenceResult {
        loss: first.loss,
        softmax_probability: different.softmax_probability.clone(),
        logits_gradient: first.logits_gradient.clone(),
    };
    assert!(!matches_outcome(&mixed, &outcomes));
    assert!(small_sum_outcomes(&[]).is_err());
    assert!(small_sum_outcomes(&[1.0; 4]).is_err());
    Ok(())
}
