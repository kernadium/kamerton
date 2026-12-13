//! Host witnesses that loss arithmetic does not depend on retained autodiff tracking.

use std::error::Error;

use burn::tensor::{Device, FloatDType, Tensor};
use kamerton_contracts::v1::TensorShape;
use kamerton_device_support::test_support::binary32_ulp_distance;

use super::{BurnGraphTarget, GraphDimensions, build_prediction};

fn assert_same_loss(target: &BurnGraphTarget<'_>) -> Result<(), Box<dyn Error>> {
    let device = Device::flex().autodiff();
    let values =
        Tensor::<2>::from_floats([[0.5, -0.75], [1.25, 0.0]], &device).cast(FloatDType::BF16);
    let dimensions = GraphDimensions {
        batch_size: 2,
        input_width: 2,
        model_width: 3,
        intermediate_width: 4,
        block_count: 1,
        output_width: 2,
    };
    let retained = build_prediction(&values.clone().require_grad(), target, dimensions)?;
    let unretained = build_prediction(&values.without_autodiff(), target, dimensions)?;
    assert!(retained.loss.device().is_autodiff());
    assert!(!unretained.loss.device().is_autodiff());
    assert_eq!(retained.identity, unretained.identity);
    assert_eq!(retained.loss.into_data(), unretained.loss.into_data());
    Ok(())
}

#[test]
fn should_preserve_mse_bits_when_prediction_tracking_is_disabled() -> Result<(), Box<dyn Error>> {
    // Given: a mean-squared-error target over the test-only host storage double.
    let shape = TensorShape::new(&[2, 2])?;
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[0.125, 1.0, -0.25, 0.5],
    };
    // When: evaluate tracked and untracked prediction losses through the production loss builder.
    let observed = assert_same_loss(&target);
    // Then: the helper's exact loss-bit and tracking assertions must all succeed.
    observed
}

#[test]
fn should_keep_native_statistics_binary32_when_bfloat16_operands_require_nonexact_statistics()
-> Result<(), Box<dyn Error>> {
    // Given: exact BF16 inputs whose probabilities and RMS statistics are not BF16-exact.
    let device = Device::flex().autodiff();
    let logits = Tensor::<2>::from_floats([[0.0, -0.375]], &device)
        .cast(FloatDType::BF16)
        .require_grad();
    let residual = Tensor::<2>::from_floats([[1.0, 0.375, 0.625]], &device).cast(FloatDType::BF16);
    let shape = TensorShape::new(&[1])?;
    let target = BurnGraphTarget::SoftmaxCrossEntropy {
        shape: &shape,
        class_index: &[0],
    };
    let dimensions = GraphDimensions {
        batch_size: 1,
        input_width: 3,
        model_width: 3,
        intermediate_width: 3,
        block_count: 1,
        output_width: 2,
    };
    // When: production loss and RMS producers retain the actual fp32 statistics.
    let loss = build_prediction(&logits, &target, dimensions)?;
    let norm = crate::engine::rms_norm_training::build_stored_rms_norm_graph(
        residual,
        Tensor::<1>::ones([3], &device),
        0.00001,
    );
    // Then: the production cast retains the independently derived FP32 loss and probability
    // through backward; the prediction adjoint crosses its BF16 store only once.
    assert_eq!(loss.loss.dtype(), burn::tensor::DType::F32);
    assert_eq!(
        loss.loss.clone().try_into_data()?.as_slice::<f32>()?[0].to_bits(),
        0x3f05_eb68
    );
    let gradients = loss.loss.backward();
    let gradient = logits
        .grad(&gradients)
        .ok_or("prediction gradient absent")?
        .try_into_data()?;
    assert_eq!(
        gradient
            .as_slice::<burn::tensor::bf16>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0xbed1, 0x3ed1]
    );
    // The RMS witness also distinguishes its FP32 statistics from a BF16 store.
    for statistic in [norm.mean_square, norm.inverse_root_mean_square] {
        assert_eq!(statistic.dtype(), burn::tensor::DType::F32);
        assert!(
            statistic
                .try_into_data()?
                .as_slice::<f32>()?
                .iter()
                .all(|value| value.to_bits() & 0xffff != 0)
        );
    }
    Ok(())
}

#[test]
fn should_preserve_cross_entropy_bits_when_prediction_tracking_is_disabled()
-> Result<(), Box<dyn Error>> {
    // Given: a cross-entropy target over the test-only host storage double.
    let shape = TensorShape::new(&[2])?;
    let target = BurnGraphTarget::SoftmaxCrossEntropy {
        shape: &shape,
        class_index: &[1, 0],
    };
    // When: evaluate tracked and untracked prediction losses through the production loss builder.
    let observed = assert_same_loss(&target);
    // Then: the helper's exact loss-bit and tracking assertions must all succeed.
    observed
}

#[rstest::rstest]
#[case::bf16_target(FloatDType::BF16, 1.0_f32)]
#[case::fp32_target(FloatDType::F32, 66049.0_f32 / 65536.0)]
fn should_keep_fp32_target_precision_and_round_bf16_target_only_once(
    #[case] dtype: FloatDType,
    #[case] expected: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: a fixed zero prediction and an exact BF16 halfway target, 257/256.
    let device = Device::flex().autodiff();
    let shape = TensorShape::new(&[1, 1])?;
    let target = BurnGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &[257.0 / 256.0],
    };
    let dimensions = GraphDimensions {
        batch_size: 1,
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 1,
        output_width: 1,
    };
    let prediction = Tensor::<2>::from_floats([[0.0]], &device).cast(dtype);
    // When: the production loss builder applies the selected store before its FP32 interior.
    let loss = build_prediction(&prediction, &target, dimensions)?;
    // Then: exact independent dyadic answers distinguish retained precision from BF16 RNE.
    assert_eq!(
        loss.loss.try_into_data()?.as_slice::<f32>()?[0].to_bits(),
        expected.to_bits()
    );
    Ok(())
}

fn reference_softmax_loss_and_probabilities(logits: &[f32], class_index: usize) -> (f32, Vec<f32>) {
    let row_maximum = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let first_maximum = logits
        .iter()
        .position(|&value| f64::from(value) == row_maximum)
        .unwrap_or(0);
    let non_maximum_sum: f64 = logits
        .iter()
        .enumerate()
        .filter(|&(index, _)| index != first_maximum)
        .map(|(_, &value)| (f64::from(value) - row_maximum).exp())
        .sum();
    let log_denominator = non_maximum_sum.ln_1p();
    let loss = (row_maximum - f64::from(logits[class_index])) + log_denominator;
    let denominator = 1.0 + non_maximum_sum;
    let probabilities = logits
        .iter()
        .map(|&value| ((f64::from(value) - row_maximum).exp() / denominator) as f32)
        .collect();
    (loss as f32, probabilities)
}

#[rstest::rstest]
#[case::ultra_confident_multi_column([0.0_f32, -17.5, -17.5, -17.5], 0)]
#[case::confident_separated([10.0_f32, 2.0, 1.0, 0.0], 0)]
#[case::below_split_threshold([0.0_f32, -0.8, -4.0, -6.0], 0)]
#[case::above_split_threshold([0.0_f32, -0.65, -4.0, -6.0], 0)]
#[case::tied_maxima_large_sum([5.0_f32, 5.0, -12.0, -12.0], 1)]
#[case::non_maximum_target([12.0_f32, -5.5, -6.0, -6.5], 2)]
fn should_match_binary64_softmax_loss_and_gradient_when_rows_span_log1p_regimes(
    #[case] row_logits: [f32; 4],
    #[case] selected_class: u32,
) -> Result<(), Box<dyn Error>> {
    // Given: logits spanning sub-ULP tails, both sides of the 0.5 split (s ~= 0.470 < 0.5 and
    // s ~= 0.543 >= 0.5), and tied maxima.
    let device = Device::flex().autodiff();
    let logits = Tensor::<2>::from_floats([row_logits], &device).require_grad();
    let shape = TensorShape::new(&[1])?;
    let target = BurnGraphTarget::SoftmaxCrossEntropy {
        shape: &shape,
        class_index: &[selected_class],
    };
    let dimensions = GraphDimensions {
        batch_size: 1,
        input_width: 4,
        model_width: 4,
        intermediate_width: 4,
        block_count: 1,
        output_width: 4,
    };
    // When: production Burn loss and autodiff backward execute in fp32.
    let loss_graph = build_prediction(&logits, &target, dimensions)?;
    let observed_loss = loss_graph.loss.clone().try_into_data()?.as_slice::<f32>()?[0];
    let gradients = loss_graph.loss.backward();
    let observed_gradient = logits
        .grad(&gradients)
        .ok_or("prediction gradient absent")?
        .try_into_data()?
        .as_slice::<f32>()?
        .to_vec();
    let (expected_loss, expected_probabilities) =
        reference_softmax_loss_and_probabilities(&row_logits, selected_class as usize);
    // Then: both loss and autodiff-derived probabilities stay within <= 2 ULP of binary64.
    // On the compensated branch (s < 0.5), Sterbenz's lemma makes (u - 1) exact with residual
    // |r| <= 0.5 ulp(u) <= 2^-24, so the omitted quadratic term 0.5*(r/u)^2 <= 2^-49 is negligible
    // and <= 2 ULP follows from elementary f32 exp/log (<= 1 ULP) plus 4-column sum/div.
    // On the direct ln(1 + s) branch (s >= 0.5, e.g. s ~= 0.543) and for the shared gradient
    // assertions, rounding (1 + s) alone can cost ~1.3 ULP of ln(1 + s), so <= 2 ULP is observed.
    assert!(observed_loss.is_finite());
    assert!(
        binary32_ulp_distance(observed_loss, expected_loss) <= 2,
        "loss ULP mismatch: observed={observed_loss:e} expected={expected_loss:e} ulp_distance={}",
        binary32_ulp_distance(observed_loss, expected_loss)
    );
    for (column, (&gradient, &expected_probability)) in observed_gradient
        .iter()
        .zip(&expected_probabilities)
        .enumerate()
    {
        if column == selected_class as usize {
            // Shifting p - 1 by +2 places both sides in [1, 2], where 1 ULP == f32::EPSILON,
            // matching binary32 (probability - 1.0) rounding without conflating cancellation.
            let ulp_distance =
                binary32_ulp_distance(gradient + 2.0_f32, expected_probability + 1.0_f32);
            assert!(
                ulp_distance <= 2,
                "selected gradient[{column}] ULP mismatch: observed={gradient:e} expected_probability={expected_probability:e} ulp_distance={ulp_distance}"
            );
        } else {
            let ulp_distance = binary32_ulp_distance(gradient, expected_probability);
            assert!(
                ulp_distance <= 2,
                "gradient[{column}] ULP mismatch: observed={gradient:e} expected={expected_probability:e} ulp_distance={ulp_distance}"
            );
        }
    }
    Ok(())
}
