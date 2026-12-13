//! Shared test-only dtype, scalar reference, trajectory, and ULP helpers for Burn and CubeCL tests.

mod conversions;
mod scalar_reference;
mod tensor_conversion;

pub use conversions::{
    assert_dtype_route_refused, assert_dtype_source_accepts_finite_edges,
    assert_dtype_source_refuses_first_nonfinite, bf16_bits, dtype_values_bfloat16,
    dtype_values_binary32, fp32_bits,
};
pub use scalar_reference::{
    DenseShape, ReductionIdentity, RmsNormForwardReference, dense_bias_gradient,
    dense_input_gradient, dense_projection, dense_weight_gradient, matrix_multiply, residual_add,
    rms_norm_backward, rms_norm_forward, stable_sigmoid,
};
pub use tensor_conversion::{
    DirectConvertFn, assert_tensor_conversion_borrows_source,
    assert_tensor_conversion_matches_frozen_bits, assert_tensor_conversion_refuses_invalid_source,
    assert_tensor_conversion_refuses_late_overflow, assert_tensor_conversion_returns_fresh_storage,
};

/// Asserts exact binary32 bit equality across two equal-length slices.
pub fn assert_binary32_bits(observed: &[f32], expected: &[f32]) {
    let observed: Vec<_> = observed.iter().map(|value| value.to_bits()).collect();
    let expected: Vec<_> = expected.iter().map(|value| value.to_bits()).collect();
    assert_eq!(observed, expected);
}

/// Asserts exact bitwise equality of loss, input gradient, and named parameter gradient slices.
pub fn assert_backward_trajectory_bits<'a>(
    observed_loss: f32,
    expected_loss: f32,
    observed_input_gradient: &[f32],
    expected_input_gradient: &[f32],
    observed_gradients: impl IntoIterator<Item = (&'a str, &'a [f32])>,
    expected_gradients: impl IntoIterator<Item = (&'a str, &'a [f32])>,
) {
    assert_eq!(observed_loss.to_bits(), expected_loss.to_bits());
    assert_binary32_bits(observed_input_gradient, expected_input_gradient);
    let observed_entries: Vec<_> = observed_gradients.into_iter().collect();
    let expected_entries: Vec<_> = expected_gradients.into_iter().collect();
    assert_eq!(observed_entries.len(), expected_entries.len());
    for ((obs_name, obs_values), (exp_name, exp_values)) in
        observed_entries.into_iter().zip(expected_entries)
    {
        assert_eq!(obs_name, exp_name);
        assert_binary32_bits(obs_values, exp_values);
    }
}

/// Computes the exact IEEE-754 binary32 ULP distance between two finite values.
#[must_use]
pub const fn binary32_ulp_distance(left: f32, right: f32) -> u32 {
    const fn ordered_key(value: f32) -> u32 {
        let bits = value.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
    ordered_key(left).abs_diff(ordered_key(right))
}

#[cfg(test)]
mod when_binary32_ulp_distance_is_measured_tests;
