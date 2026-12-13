//! Discriminating native-statistic stores, not tolerance or envelope qualification.

use super::*;
use crate::engine::normalization;
use crate::kernels::MatrixProductExecution;
use kamerton_contracts::v1::ElementDataType;

#[test]
fn should_keep_native_statistics_binary32_when_bfloat16_operands_produce_nonexact_statistics()
-> Result<(), EngineError> {
    // Given: exact BF16 inputs but probabilities and divide-by-three RMS statistics not in BF16.
    let profile = ComputeProfile::BFloat16;
    let logits = LogicalTensor::store(vec![0.0, -0.375], 1, 2, profile)?;
    let input = LogicalTensor::store(vec![1.0, 0.375, 0.625], 1, 3, profile)?;
    let scale = LogicalTensor::store(vec![1.0; 3], 1, 3, profile)?;
    let execution = MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    // When: the actual loss statistic and RMS forward implementation retain their statistics.
    let mut probability = [0.0_f32; 2];
    softmax_row(&logits, 0, &mut probability);
    let normalization = normalization::forward(&input, &scale, 0.00001, profile, execution)?;
    let execution = crate::kernels::MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    let (_, gradient) = cross_entropy(&logits, &[0], profile, &execution)?;
    // Then: each retained fp32 statistic has nonzero low16 bits; only the gradient narrows.
    for statistic in [
        probability[0],
        normalization.mean_square[0],
        normalization.reciprocal[0],
    ] {
        assert!(statistic.is_finite());
        assert_ne!(statistic.to_bits() & 0xffff, 0);
    }
    let stored = gradient.record("prediction_gradient")?;
    assert_eq!(stored.data_type(), ElementDataType::BFloat16);
    assert_eq!(stored.payload(), [0xd1, 0xbe, 0xd1, 0x3e]);
    Ok(())
}

#[test]
fn should_refuse_overflowed_rms_statistics_before_they_are_consumed() -> Result<(), EngineError> {
    // Given: admitted finite binary32 operands whose squared contraction overflows.
    let profile = ComputeProfile::Binary32;
    let input = LogicalTensor::store(vec![f32::MAX; 3], 1, 3, profile)?;
    let scale = LogicalTensor::store(vec![1.0; 3], 1, 3, profile)?;
    let execution = MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    // When: the production RMS path evaluates the overflowing contraction.
    // Then: the produced statistic refuses, not a finite zero normalized result.
    assert!(matches!(
        normalization::forward(&input, &scale, 0.00001, profile, execution),
        Err(EngineError::NonFinite)
    ));
    Ok(())
}

#[rstest::rstest]
#[case::zero(0.0)]
#[case::negative(-0.00001)]
fn should_classify_nonpositive_rms_epsilon_as_configuration_not_shape(
    #[case] epsilon: f64,
) -> Result<(), EngineError> {
    // Given: admitted finite operands and correct geometry, but invalid RMS configuration.
    let profile = ComputeProfile::Binary32;
    let input = LogicalTensor::store(vec![1.0], 1, 1, profile)?;
    let execution = MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    // When: the production RMS path admits the supplied epsilon.
    // Then: this is the exact model-configuration refusal, not a tensor shape error.
    assert!(matches!(
        normalization::forward(&input, &input, epsilon, profile, execution),
        Err(EngineError::Configuration(
            crate::configuration::ConfigurationError::Semantic(
                "rms_epsilon must be finite and greater than zero"
            )
        ))
    ));
    Ok(())
}

fn reference_binary64_cross_entropy(logits: &[f32], label: usize) -> f32 {
    let maximum = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_exp = 0.0_f64;
    for &logit in logits {
        sum_exp += (f64::from(logit) - maximum).exp();
    }
    (sum_exp.ln() + (maximum - f64::from(logits[label]))) as f32
}

fn positive_f32_ulp_distance(left: f32, right: f32) -> u32 {
    assert!(left.is_finite() && right.is_finite());
    assert!(left >= 0.0 && right >= 0.0);
    left.to_bits().abs_diff(right.to_bits())
}

#[rstest::rstest]
#[case::middle_maximum(&[-17.5_f32, -17.5, 0.0, -17.5], 2, 1)]
#[case::tied_maximum(&[0.0_f32, -17.5, 0.0], 0, 1)]
#[case::non_argmax_label(&[-17.5_f32, 0.0, -17.5, -2.0], 3, 1)]
fn should_avoid_ln_1p_cancellation_when_softmax_cross_entropy_evaluates_extreme_logits(
    #[case] row_logits: &[f32],
    #[case] label: usize,
    #[case] max_ulp: u32,
) -> Result<(), EngineError> {
    // Given: exact BF16-representable logits where naive ln(1 + sum) loses small tail mass.
    let profile = ComputeProfile::BFloat16;
    let logits = LogicalTensor::store(row_logits.to_vec(), 1, row_logits.len(), profile)?;
    let expected = reference_binary64_cross_entropy(row_logits, label);
    // When: the optimized softmax cross-entropy loss evaluates the row in pure binary32.
    let execution = crate::kernels::MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: None,
        completed_products: None,
    };
    let (observed, _) = cross_entropy(&logits, &[label as u32], profile, &execution)?;
    // Then: observed binary32 loss stays strictly positive and within the stated ULP bound of f64.
    assert!(observed > 0.0_f32);
    assert!(
        positive_f32_ulp_distance(observed, expected) <= max_ulp,
        "observed={observed:e} expected={expected:e} ulp={}",
        positive_f32_ulp_distance(observed, expected)
    );
    Ok(())
}
