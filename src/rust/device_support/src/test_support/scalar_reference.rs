//! Backend-free scalar test reference equations shared by Burn and CubeCL unit tests.

/// Dimensions for a row-major dense projection `output[rows, output_width] = input[rows, input_width] * weight^T`.
#[derive(Clone, Copy, Debug)]
pub struct DenseShape {
    /// Batch size (number of input/output rows).
    pub rows: usize,
    /// Input feature width.
    pub input_width: usize,
    /// Output feature width.
    pub output_width: usize,
}

/// Initial binary32 reduction identity for scalar test reference equations.
///
/// In IEEE-754 round-to-nearest-even, `-0.0` is the additive identity used by
/// `Iterator::sum::<f32>()` (preserving `-0.0` when every term is `-0.0`), whereas an explicit
/// `+0.0_f32` loop or `fold(0.0_f32, ...)` canonicalizes `-0.0` to `+0.0`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionIdentity {
    /// Matches `Iterator::sum::<f32>()` and unseeded pairwise addition (`-0.0_f32`).
    NegativeZero,
    /// Matches explicit `0.0_f32` loop accumulation and `fold(0.0_f32, ...)` (`+0.0_f32`).
    PositiveZero,
}

fn reduce_f32(values: impl Iterator<Item = f32>, identity: ReductionIdentity) -> f32 {
    match identity {
        ReductionIdentity::NegativeZero => values.sum(),
        ReductionIdentity::PositiveZero => {
            values.fold(0.0_f32, |accumulator, value| accumulator + value)
        }
    }
}

/// Branch-stable binary32 sigmoid matching the project's scalar test references.
#[must_use]
pub fn stable_sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

/// Computes `input * weight^T` in binary32, applying `store` at each logical output element.
#[must_use]
pub fn dense_projection(
    input: &[f32],
    weight: &[f32],
    shape: DenseShape,
    identity: ReductionIdentity,
    mut store: impl FnMut(f32) -> f32,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(shape.rows * shape.output_width);
    for row in input.chunks_exact(shape.input_width) {
        for weight_row in weight.chunks_exact(shape.input_width) {
            let value = reduce_f32(
                row.iter().zip(weight_row).map(|(left, right)| left * right),
                identity,
            );
            output.push(store(value));
        }
    }
    assert_eq!(output.len(), shape.rows * shape.output_width);
    output
}

/// Computes `gradient * weight` in binary32, applying `store` at each logical output element.
#[must_use]
pub fn dense_input_gradient(
    gradient: &[f32],
    weight: &[f32],
    shape: DenseShape,
    identity: ReductionIdentity,
    mut store: impl FnMut(f32) -> f32,
) -> Vec<f32> {
    let mut output = Vec::with_capacity(shape.rows * shape.input_width);
    for row in gradient.chunks_exact(shape.output_width) {
        for column in 0..shape.input_width {
            let value = reduce_f32(
                row.iter()
                    .enumerate()
                    .map(|(index, grad)| grad * weight[index * shape.input_width + column]),
                identity,
            );
            output.push(store(value));
        }
    }
    output
}

/// Computes `gradient^T * input` along with the per-entry sum of absolute products for error floors.
#[must_use]
pub fn dense_weight_gradient(
    input: &[f32],
    gradient: &[f32],
    shape: DenseShape,
    identity: ReductionIdentity,
) -> (Vec<f32>, Vec<f32>) {
    let mut values = Vec::with_capacity(shape.output_width * shape.input_width);
    let mut absolute_term_sums = Vec::with_capacity(shape.output_width * shape.input_width);
    for output in 0..shape.output_width {
        for input_column in 0..shape.input_width {
            let terms = (0..shape.rows).map(|row| {
                gradient[row * shape.output_width + output]
                    * input[row * shape.input_width + input_column]
            });
            values.push(reduce_f32(terms.clone(), identity));
            absolute_term_sums.push(reduce_f32(terms.map(f32::abs), identity));
        }
    }
    (values, absolute_term_sums)
}

/// Reduces output gradients across rows to produce the bias gradient vector.
#[must_use]
pub fn dense_bias_gradient(
    gradient: &[f32],
    rows: usize,
    output_width: usize,
    identity: ReductionIdentity,
) -> Vec<f32> {
    (0..output_width)
        .map(|column| {
            reduce_f32(
                (0..rows).map(|row| gradient[row * output_width + column]),
                identity,
            )
        })
        .collect()
}

/// Computes row-major binary32 matrix multiplication `left[rows, shared] * right[shared, cols]`.
#[must_use]
pub fn matrix_multiply(
    left: &[f32],
    right: &[f32],
    rows: usize,
    shared: usize,
    cols: usize,
) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let mut accumulator = 0.0_f32;
            for shared_index in 0..shared {
                accumulator += left[row * shared + shared_index] * right[shared_index * cols + col];
            }
            values.push(accumulator);
        }
    }
    values
}

/// Forward outputs and per-row statistics from scalar RMSNorm evaluation.
#[derive(Clone, Debug)]
pub struct RmsNormForwardReference {
    /// Per-row mean squared residual value.
    pub mean_square: Vec<f32>,
    /// Per-row reciprocal root-mean-square scale factor.
    pub inverse_rms: Vec<f32>,
    /// Normalized and scaled activation output with `store` applied per element.
    pub output: Vec<f32>,
}

/// Evaluates row-wise RMSNorm forward in binary32, applying `store` at each output element.
#[must_use]
pub fn rms_norm_forward(
    input: &[f32],
    scale: &[f32],
    epsilon: f32,
    mut store: impl FnMut(f32) -> f32,
) -> RmsNormForwardReference {
    let width = scale.len();
    let rows = input.len() / width;
    let mut mean_square = Vec::with_capacity(rows);
    let mut inverse_rms = Vec::with_capacity(rows);
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width) {
        let row_mean_square =
            row.iter().fold(0.0_f32, |sum, value| sum + value * value) / width as f32;
        let row_inverse = 1.0 / (row_mean_square + epsilon).sqrt();
        mean_square.push(row_mean_square);
        inverse_rms.push(row_inverse);
        output.extend(
            row.iter()
                .zip(scale)
                .map(|(value, weight)| store((value * row_inverse) * weight)),
        );
    }
    RmsNormForwardReference {
        mean_square,
        inverse_rms,
        output,
    }
}

/// Evaluates row-wise RMSNorm backward in binary32, applying `store` to input gradients and
/// `scale_term(gradient, input, inverse_rms)` to preserve engine-specific FP32 association order.
#[must_use]
pub fn rms_norm_backward(
    input: &[f32],
    scale: &[f32],
    inverse_rms: &[f32],
    gradient: &[f32],
    projection_identity: ReductionIdentity,
    mut store: impl FnMut(f32) -> f32,
    mut scale_term: impl FnMut(f32, f32, f32) -> f32,
) -> (Vec<f32>, Vec<f32>) {
    let width = scale.len();
    let mut input_gradient = Vec::with_capacity(gradient.len());
    let mut scale_gradient = vec![0.0_f32; width];
    for (row_index, (row, grad)) in input
        .chunks_exact(width)
        .zip(gradient.chunks_exact(width))
        .enumerate()
    {
        let inv = inverse_rms[row_index];
        let inv_cubed = (inv * inv) * inv;
        let projection = reduce_f32(
            row.iter()
                .zip(grad)
                .zip(scale)
                .map(|((x, g), s)| (g * s) * x),
            projection_identity,
        ) / width as f32;
        for column in 0..width {
            let direct = (grad[column] * scale[column]) * inv;
            let correction = (row[column] * inv_cubed) * projection;
            input_gradient.push(store(direct - correction));
            scale_gradient[column] += scale_term(grad[column], row[column], inv);
        }
    }
    (input_gradient, scale_gradient)
}

/// Computes elementwise binary32 residual addition, applying `store` at each output element.
#[must_use]
pub fn residual_add(left: &[f32], right: &[f32], mut store: impl FnMut(f32) -> f32) -> Vec<f32> {
    left.iter().zip(right).map(|(a, b)| store(a + b)).collect()
}

#[cfg(test)]
mod when_scalar_reference_reductions_are_evaluated_tests {
    use super::*;

    #[test]
    fn should_preserve_negative_zero_bits_when_negative_zero_identity_reduces_single_negative_zero()
    {
        // Given: single-term inputs whose scalar product or gradient term is literal -0.0.
        let shape = DenseShape {
            rows: 1,
            input_width: 1,
            output_width: 1,
        };
        let one = [1.0_f32];
        let negative_zero = [-0.0_f32];

        // When: each shared reduction evaluates with ReductionIdentity::NegativeZero.
        let projected = dense_projection(
            &negative_zero,
            &one,
            shape,
            ReductionIdentity::NegativeZero,
            core::convert::identity,
        );
        let input_grad = dense_input_gradient(
            &negative_zero,
            &one,
            shape,
            ReductionIdentity::NegativeZero,
            core::convert::identity,
        );
        let (weight_grad, abs_sum) =
            dense_weight_gradient(&one, &negative_zero, shape, ReductionIdentity::NegativeZero);
        let bias_grad = dense_bias_gradient(&negative_zero, 1, 1, ReductionIdentity::NegativeZero);
        let (rms_input_grad, rms_scale_grad) = rms_norm_backward(
            &one,
            &one,
            &one,
            &negative_zero,
            ReductionIdentity::NegativeZero,
            core::convert::identity,
            |grad, x, inv| grad * (x * inv),
        );

        // Then: Iterator::sum::<f32>() preserves 0x8000_0000 and (-0.0) - (-0.0) yields 0x0000_0000.
        assert_eq!(projected[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(input_grad[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(weight_grad[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(abs_sum[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(bias_grad[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(rms_input_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_scale_grad[0].to_bits(), 0x0000_0000_u32);
    }

    #[test]
    fn should_canonicalize_negative_zero_bits_when_positive_zero_identity_accumulates() {
        // Given: single-term inputs whose scalar product or gradient term is literal -0.0.
        let shape = DenseShape {
            rows: 1,
            input_width: 1,
            output_width: 1,
        };
        let one = [1.0_f32];
        let negative_zero = [-0.0_f32];

        // When: each explicit +0.0 reduction evaluates those inputs.
        let projected = dense_projection(
            &negative_zero,
            &one,
            shape,
            ReductionIdentity::PositiveZero,
            core::convert::identity,
        );
        let input_grad = dense_input_gradient(
            &negative_zero,
            &one,
            shape,
            ReductionIdentity::PositiveZero,
            core::convert::identity,
        );
        let (weight_grad, abs_sum) =
            dense_weight_gradient(&one, &negative_zero, shape, ReductionIdentity::PositiveZero);
        let bias_grad = dense_bias_gradient(&negative_zero, 1, 1, ReductionIdentity::PositiveZero);
        let matmul = matrix_multiply(&negative_zero, &one, 1, 1, 1);
        let (rms_input_grad, rms_scale_grad) = rms_norm_backward(
            &one,
            &one,
            &one,
            &negative_zero,
            ReductionIdentity::PositiveZero,
            core::convert::identity,
            |grad, x, inv| (grad * x) * inv,
        );

        // Then: +0.0 + (-0.0) canonicalizes to 0x0000_0000 and (-0.0) - (+0.0) yields 0x8000_0000.
        assert_eq!(projected[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(input_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(weight_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(abs_sum[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(bias_grad[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(matmul[0].to_bits(), 0x0000_0000_u32);
        assert_eq!(rms_input_grad[0].to_bits(), 0x8000_0000_u32);
        assert_eq!(rms_scale_grad[0].to_bits(), 0x0000_0000_u32);
    }
}
