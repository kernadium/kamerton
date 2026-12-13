//! BF16 segment witnesses, compiled only with their ROCm test callers.

use super::WeightGradient;
use burn::tensor::bf16;

pub(in crate::engine) struct ResidualBlockReference {
    pub(in crate::engine) next_residual_stream: Vec<bf16>,
    pub(in crate::engine) residual_stream_gradient: Vec<bf16>,
    pub(in crate::engine) normalization_scale_gradient: Vec<f32>,
    pub(in crate::engine) up_weight_gradient: WeightGradient,
    pub(in crate::engine) gate_weight_gradient: WeightGradient,
    pub(in crate::engine) down_weight_gradient: WeightGradient,
}

pub(in crate::engine) fn evaluate(
    residual_stream: &[f32; 4],
    result_gradient: &[f32; 4],
    rms_epsilon: f32,
    normalization_scale: &[f32],
    up_weight: &[f32],
    gate_weight: &[f32],
    down_weight: &[f32],
) -> ResidualBlockReference {
    let residual_stream = residual_stream.map(stored);
    let result_gradient = result_gradient.map(stored);
    let normalization_scale: Vec<_> = normalization_scale.iter().copied().map(stored).collect();
    let up_weight: Vec<_> = up_weight.iter().copied().map(stored).collect();
    let gate_weight: Vec<_> = gate_weight.iter().copied().map(stored).collect();
    let down_weight: Vec<_> = down_weight.iter().copied().map(stored).collect();
    let normalized = rms_forward(&residual_stream, &normalization_scale, rms_epsilon);
    let up_projection = projection(&normalized, &up_weight, 2, 2, 2);
    let gate_projection = projection(&normalized, &gate_weight, 2, 2, 2);
    let internal_silu: Vec<_> = gate_projection
        .iter()
        .map(|gate| *gate * stable_sigmoid(*gate))
        .collect();
    let gated_activation: Vec<_> = up_projection
        .iter()
        .zip(&internal_silu)
        .map(|(up, silu)| stored(*up * *silu))
        .collect();
    let down_projection = projection(&gated_activation, &down_weight, 2, 2, 2);
    let next_residual_stream = residual_stream
        .iter()
        .zip(&down_projection)
        .map(|(residual, down)| bf16::from_f32(stored(*residual + *down)))
        .collect();

    let down_weight_gradient = weight_gradient(&gated_activation, &result_gradient, 2, 2, 2);
    let gated_gradient = input_gradient(&result_gradient, &down_weight, 2, 2, 2);
    let up_projection_gradient: Vec<_> = gated_gradient
        .iter()
        .zip(&internal_silu)
        .map(|(gradient, silu)| stored(*gradient * *silu))
        .collect();
    let gate_projection_gradient: Vec<_> = gated_gradient
        .iter()
        .zip(&up_projection)
        .zip(&gate_projection)
        .map(|((gradient, up), gate)| {
            let sigmoid = stable_sigmoid(*gate);
            let derivative = sigmoid + (*gate * sigmoid) * (1.0 - sigmoid);
            stored((*gradient * *up) * derivative)
        })
        .collect();
    let up_weight_gradient = weight_gradient(&normalized, &up_projection_gradient, 2, 2, 2);
    let gate_weight_gradient = weight_gradient(&normalized, &gate_projection_gradient, 2, 2, 2);
    let up_input_gradient = input_gradient(&up_projection_gradient, &up_weight, 2, 2, 2);
    let gate_input_gradient = input_gradient(&gate_projection_gradient, &gate_weight, 2, 2, 2);
    let normalized_gradient: Vec<_> = up_input_gradient
        .iter()
        .zip(gate_input_gradient)
        .map(|(up, gate)| stored(*up + gate))
        .collect();
    let (rms_residual_gradient, normalization_scale_gradient) = rms_backward(
        &residual_stream,
        &normalization_scale,
        &normalized_gradient,
        rms_epsilon,
    );
    let residual_stream_gradient = result_gradient
        .iter()
        .zip(rms_residual_gradient)
        .map(|(identity, rms)| bf16::from_f32(stored(*identity + rms)))
        .collect();
    ResidualBlockReference {
        next_residual_stream,
        residual_stream_gradient,
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
        down_weight_gradient,
    }
}

pub(in crate::engine) fn rms_forward(residual: &[f32], scale: &[f32], epsilon: f32) -> Vec<f32> {
    kamerton_device_support::test_support::rms_norm_forward(residual, scale, epsilon, stored).output
}

pub(in crate::engine) fn rms_backward(
    residual: &[f32],
    scale: &[f32],
    gradient: &[f32],
    epsilon: f32,
) -> (Vec<f32>, Vec<f32>) {
    let forward =
        kamerton_device_support::test_support::rms_norm_forward(residual, scale, epsilon, stored);
    kamerton_device_support::test_support::rms_norm_backward(
        residual,
        scale,
        &forward.inverse_rms,
        gradient,
        kamerton_device_support::test_support::ReductionIdentity::NegativeZero,
        stored,
        |grad, x, inv| grad * x * inv,
    )
}

pub(in crate::engine) fn projection(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> Vec<f32> {
    kamerton_device_support::test_support::dense_projection(
        input,
        weight,
        kamerton_device_support::test_support::DenseShape {
            rows,
            input_width,
            output_width,
        },
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
        stored,
    )
}

pub(in crate::engine) fn input_gradient(
    gradient: &[f32],
    weight: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> Vec<f32> {
    kamerton_device_support::test_support::dense_input_gradient(
        gradient,
        weight,
        kamerton_device_support::test_support::DenseShape {
            rows,
            input_width,
            output_width,
        },
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
        stored,
    )
}

pub(in crate::engine) fn weight_gradient(
    input: &[f32],
    gradient: &[f32],
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> WeightGradient {
    let (values, absolute_term_sums) = kamerton_device_support::test_support::dense_weight_gradient(
        input,
        gradient,
        kamerton_device_support::test_support::DenseShape {
            rows,
            input_width,
            output_width,
        },
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
    );
    WeightGradient {
        values,
        absolute_term_sums,
    }
}

fn stable_sigmoid(value: f32) -> f32 {
    kamerton_device_support::test_support::stable_sigmoid(value)
}

pub(in crate::engine) fn stored(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

#[cfg(test)]
mod when_burn_segment_reference_preserves_signed_zero_tests {
    use super::*;

    #[test]
    fn should_preserve_original_signed_zero_identities_when_segment_reference_evaluates() {
        // Given: single-term negative-zero dense inputs and two-lane negative-zero RMSNorm gradients.
        let one = [1.0_f32];
        let negative_zero = [-0.0_f32];
        let ones = [1.0_f32; 4];
        let scale = [1.0_f32; 2];
        let negative_zeros = [-0.0_f32; 4];

        // When: the segment reference evaluates dense and RMSNorm backward paths.
        let projected = projection(&negative_zero, &one, 1, 1, 1);
        let input_grad = input_gradient(&negative_zero, &one, 1, 1, 1);
        let weight_grad = weight_gradient(&one, &negative_zero, 1, 1, 1);
        let (rms_input_grad, rms_scale_grad) = rms_backward(&ones, &scale, &negative_zeros, 0.0);

        // Then: explicit +0.0 dense loops yield 0x0000_0000 and pairwise (-0.0 + -0.0) yields +0.0 after subtraction.
        assert_eq!(projected[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(input_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(weight_grad.values[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_input_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_scale_grad[0].to_bits(), 0x0000_0000_u32);
    }
}
