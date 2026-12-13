//! Independent binary64 reference tests verifying CubeCL compensated binary32 log1p softmax.

use std::error::Error;

use kamerton_device_support::test_support::binary32_ulp_distance;
use rstest::rstest;

use super::*;

struct Binary64SoftmaxReference {
    loss: f32,
    probabilities: Vec<f32>,
    logits_gradient: Vec<f32>,
    selected_shifted_gradient: Vec<f32>,
}

fn binary64_reference(
    batch_size: usize,
    output_width: usize,
    logits: &[f32],
    class_index: &[u32],
    loss_gradient: f32,
) -> Binary64SoftmaxReference {
    let mut probabilities = Vec::with_capacity(logits.len());
    let mut logits_gradient = Vec::with_capacity(logits.len());
    let mut selected_shifted_gradient = Vec::with_capacity(logits.len());
    let mut loss_sum = 0.0_f64;
    let gradient_scale = f64::from(loss_gradient) / (batch_size as f64);
    for row_index in 0..batch_size {
        let row = &logits[row_index * output_width..(row_index + 1) * output_width];
        let maximum = row
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |maximum_accumulator, value| {
                maximum_accumulator.max(f64::from(value))
            });
        let first_maximum_column = row
            .iter()
            .position(|value| f64::from(*value) == maximum)
            .unwrap_or(0);
        let non_maximum_sum: f64 = row
            .iter()
            .enumerate()
            .filter_map(|(column_index, value)| {
                (column_index != first_maximum_column)
                    .then_some((f64::from(*value) - maximum).exp())
            })
            .sum();
        let denominator = 1.0_f64 + non_maximum_sum;
        let selected = class_index[row_index] as usize;
        let row_loss = non_maximum_sum.ln_1p() + (maximum - f64::from(row[selected]));
        loss_sum += row_loss;
        for value in row {
            let probability = (f64::from(*value) - maximum).exp() / denominator;
            probabilities.push(probability as f32);
            logits_gradient.push((probability * gradient_scale) as f32);
            selected_shifted_gradient.push(((probability + 1.0_f64) * gradient_scale) as f32);
        }
    }
    Binary64SoftmaxReference {
        loss: (loss_sum / (batch_size as f64)) as f32,
        probabilities,
        logits_gradient,
        selected_shifted_gradient,
    }
}

#[rstest]
#[case::confident_four_class_tail([1, 4], &[0.0_f32, -17.5, -17.5, -17.5], &[0_u32], 1.0_f32)]
#[case::sub_ulp_tail([1, 4], &[0.0_f32, -20.0, -22.0, -25.0], &[0_u32], 1.0_f32)]
#[case::below_split_threshold([1, 4], &[0.0_f32, -0.8, -4.0, -6.0], &[0_u32], 1.0_f32)]
#[case::above_split_threshold([1, 4], &[0.0_f32, -0.65, -4.0, -6.0], &[0_u32], 1.0_f32)]
#[case::tied_maxima_with_small_tail([1, 4], &[5.0_f32, 5.0, -12.0, -12.0], &[1_u32], 1.0_f32)]
#[case::non_max_target_two_rows(
    [2, 4],
    &[1.0_f32, 10.0, -5.0, -8.0, 0.0, -17.5, -18.0, -19.0],
    &[0_u32, 0_u32],
    0.5_f32
)]
fn should_match_binary64_reference_within_two_ulps_when_rows_are_confident_or_tied(
    #[case] dimensions: [u64; 2],
    #[case] logits: &[f32],
    #[case] class_index: &[u32],
    #[case] loss_gradient: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: multi-column logits spanning sub-ULP tails and both sides of the 0.5 split
    // (s ~= 0.4701 < 0.5 and s ~= 0.5428 >= 0.5) where `(1 + s).ln()` cancels.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    let logits_shape = TensorShape::new(&dimensions)?;
    let class_shape = TensorShape::new(&[dimensions[0]])?;
    let forward_request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        logits,
        &class_shape,
        class_index,
    )?;
    let backward_request =
        SoftmaxCrossEntropyBackwardHostRequest::new(&class_shape, class_index, loss_gradient)?;

    // When: CubeCL executes forward and backward on CPU and is compared against binary64.
    let mut forward = execute_softmax_cross_entropy_forward_unattested(&device, forward_request)?;
    let backward =
        execute_softmax_cross_entropy_backward_unattested(&device, &mut forward, backward_request)?;
    let batch_size = dimensions[0] as usize;
    let output_width = dimensions[1] as usize;
    let reference =
        binary64_reference(batch_size, output_width, logits, class_index, loss_gradient);
    let gradient_scale = loss_gradient / (batch_size as f32);

    // Then: loss, probabilities, and backward gradients agree within 2 ULPs of independent binary64.
    // On the compensated branch (s < 0.5), Sterbenz's lemma makes (u - 1) exact with |r| <= 0.5
    // ulp(u) <= 2^-24, so the omitted quadratic term 0.5*(r/u)^2 <= 2^-49 sits 25 bits below f32
    // and <= 2 ULP covers f32 exp/log (<= 1 ULP) plus 4-column sum and final division/addition.
    // On the direct ln(1 + s) branch (s >= 0.5, e.g. s ~= 0.5428) and for the shared probability
    // and gradient assertions, rounding (1 + s) alone can cost ~1.3 ULP of ln(1 + s), so <= 2 ULP
    // is observed against binary64 rather than derived from a tighter analytical bound.
    assert!(
        binary32_ulp_distance(forward.loss(), reference.loss) <= 2,
        "loss mismatch: observed={:e} ({:#010x}) reference={:e} ({:#010x})",
        forward.loss(),
        forward.loss().to_bits(),
        reference.loss,
        reference.loss.to_bits()
    );
    for (index, (&observed, &expected)) in forward
        .softmax_probability()
        .iter()
        .zip(&reference.probabilities)
        .enumerate()
    {
        assert!(
            binary32_ulp_distance(observed, expected) <= 2,
            "probability[{index}] mismatch: observed={observed:e} expected={expected:e}"
        );
    }
    for (index, &observed) in backward.logits_gradient().iter().enumerate() {
        let row_index = index / output_width;
        let column_index = index % output_width;
        if column_index == class_index[row_index] as usize {
            // Shifting (p - 1) * scale by +2 * scale places both sides in [1, 2] * scale,
            // matching binary32 (probability - 1.0) rounding without conflating cancellation.
            let expected_shifted = reference.selected_shifted_gradient[index];
            let ulp_distance =
                binary32_ulp_distance(observed + 2.0_f32 * gradient_scale, expected_shifted);
            assert!(
                ulp_distance <= 2,
                "selected logits_gradient[{index}] mismatch: observed={observed:e} expected_shifted={expected_shifted:e} ulp_distance={ulp_distance}"
            );
        } else {
            let expected = reference.logits_gradient[index];
            let ulp_distance = binary32_ulp_distance(observed, expected);
            assert!(
                ulp_distance <= 2,
                "logits_gradient[{index}] mismatch: observed={observed:e} expected={expected:e} ulp_distance={ulp_distance}"
            );
        }
    }
    Ok(())
}
