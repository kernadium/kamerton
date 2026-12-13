//! Independent scalar GRAPH equations: selected stores only at logical outputs.

use super::block::WeightGradient;
use kamerton_configuration::NumericDataType;
use kamerton_device_support::test_support as shared;

#[derive(Clone, Copy)]
pub(super) struct Stores(pub(super) NumericDataType);

impl Stores {
    pub(super) fn activation(self, value: f32) -> f32 {
        match self.0 {
            NumericDataType::Bfloat16 => burn::tensor::bf16::from_f32(value).to_f32(),
            NumericDataType::Float32 => value,
            NumericDataType::Float16 | NumericDataType::Float64 => {
                unreachable!("the reference admits only the model's FP32/BF16 routes")
            }
        }
    }

    pub(super) fn values(self, values: &[f32]) -> Vec<f32> {
        values.iter().map(|value| self.activation(*value)).collect()
    }
}

pub(super) fn sigmoid(value: f32) -> f32 {
    shared::stable_sigmoid(value)
}

pub(super) fn projection(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> Vec<f32> {
    shared::dense_projection(
        input,
        weight,
        shared::DenseShape {
            rows,
            input_width,
            output_width,
        },
        shared::ReductionIdentity::NegativeZero,
        core::convert::identity,
    )
}

pub(super) fn input_gradient(
    gradient: &[f32],
    weight: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
    stores: Stores,
) -> Vec<f32> {
    shared::dense_input_gradient(
        gradient,
        weight,
        shared::DenseShape {
            rows,
            input_width,
            output_width,
        },
        shared::ReductionIdentity::NegativeZero,
        |value| stores.activation(value),
    )
}

pub(super) fn weight_gradient(
    input: &[f32],
    gradient: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> WeightGradient {
    let (values, absolute_term_sums) = shared::dense_weight_gradient(
        input,
        gradient,
        shared::DenseShape {
            rows,
            input_width,
            output_width,
        },
        shared::ReductionIdentity::NegativeZero,
    );
    WeightGradient {
        values,
        absolute_term_sums,
    }
}

pub(super) struct Rms {
    pub(super) input: Vec<f32>,
    pub(super) scale: Vec<f32>,
    pub(super) inverse: Vec<f32>,
    pub(super) output: Vec<f32>,
}

pub(super) fn rms(input: &[f32], scale: &[f32], epsilon: f32, stores: Stores) -> Rms {
    let forward = shared::rms_norm_forward(input, scale, epsilon, |value| stores.activation(value));
    Rms {
        input: input.to_vec(),
        scale: scale.to_vec(),
        inverse: forward.inverse_rms,
        output: forward.output,
    }
}

pub(super) fn rms_backward(rms: &Rms, gradient: &[f32], stores: Stores) -> (Vec<f32>, Vec<f32>) {
    // A scale is a master parameter: its row-reduced gradient is stored in FP32, never BF16.
    shared::rms_norm_backward(
        &rms.input,
        &rms.scale,
        &rms.inverse,
        gradient,
        shared::ReductionIdentity::NegativeZero,
        |value| stores.activation(value),
        |grad, x, inv| grad * (x * inv),
    )
}

pub(super) fn add(left: &[f32], right: &[f32], stores: Stores) -> Vec<f32> {
    shared::residual_add(left, right, |value| stores.activation(value))
}

#[cfg(test)]
mod when_burn_scalar_reference_preserves_signed_zero_tests {
    use super::*;

    #[test]
    fn should_preserve_negative_zero_bits_when_burn_scalar_reference_reduces_single_negative_zero()
    {
        // Given: single-term inputs whose scalar product or gradient term is IEEE-754 negative zero.
        let one = [1.0_f32];
        let negative_zero = [-0.0_f32];
        let stores = Stores(NumericDataType::Float32);
        let rms_state = Rms {
            input: vec![1.0_f32],
            scale: vec![1.0_f32],
            inverse: vec![1.0_f32],
            output: vec![1.0_f32],
        };

        // When: Burn's scalar dense and RMSNorm reference equations evaluate those inputs.
        let projected = projection(&negative_zero, &one, 1, 1, 1);
        let input_grad = input_gradient(&negative_zero, &one, 1, 1, 1, stores);
        let weight_grad = weight_gradient(&one, &negative_zero, 1, 1, 1);
        let (rms_input_grad, rms_scale_grad) = rms_backward(&rms_state, &negative_zero, stores);

        // Then: Iterator::sum::<f32>() reductions preserve 0x8000_0000 and (-0.0) - (-0.0) yields +0.0.
        assert_eq!(projected[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(input_grad[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(weight_grad.values[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(weight_grad.absolute_term_sums[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_input_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_scale_grad[0].to_bits(), 0x0000_0000_u32);
    }
}
