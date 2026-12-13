//! Existing exact stored-value comparisons and the independent two-term contraction floor.

use super::super::BurnGraphBackwardResult;
use super::CompleteBackwardReference;

pub(in crate::engine) fn assert_binary32_bits(observed: &[f32], expected: &[f32]) {
    kamerton_device_support::test_support::assert_binary32_bits(observed, expected);
}

pub(in crate::engine) fn assert_binary32_weight_gradient_within_reference_derived_floor(
    observed: &[f32],
    expected: &[f32],
    absolute_term_sums: &[f32],
) {
    assert_eq!(observed.len(), expected.len());
    assert_eq!(observed.len(), absolute_term_sums.len());
    let error_norm = observed
        .iter()
        .zip(expected)
        .map(|(observed, expected)| f64::from(*observed) - f64::from(*expected))
        .map(|error| error * error)
        .sum::<f64>()
        .sqrt();
    let absolute_sum_norm = absolute_term_sums
        .iter()
        .map(|value| f64::from(*value))
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let reference_unit_roundoff = 2.0_f64.powi(-53);
    let engine_unit_roundoff = 2.0_f64.powi(-24);
    // Original two-row unit-witness floor, unchanged. The B4 dyadic witness intentionally
    // imposes this stricter comparison too; it is not a shape-derived B4 bound or TOL asset.
    let reduction_extent = 2.0;
    let reference_depth = 1.0;
    let absolute_near_zero_floor = 2.0
        * absolute_sum_norm
        * (reference_unit_roundoff * reference_depth + engine_unit_roundoff * reduction_extent);
    assert!(
        error_norm <= absolute_near_zero_floor,
        "weight-gradient error norm {error_norm:e} exceeded reference-derived floor {absolute_near_zero_floor:e}"
    );
}

pub(in crate::engine) fn assert_matches_manual_reference(
    observed: &BurnGraphBackwardResult,
    expected: &CompleteBackwardReference,
) {
    assert_binary32_bits(observed.input_gradient_values(), &expected.input_gradient);
    assert_eq!(
        observed.gradient_registry().len(),
        expected.parameter_gradients.len()
    );
    for (observed, expected) in observed
        .gradient_registry()
        .entries()
        .iter()
        .zip(&expected.parameter_gradients)
    {
        assert_eq!(observed.canonical_name(), expected.canonical_name);
        if let Some(absolute_term_sums) = &expected.absolute_term_sums {
            assert_binary32_weight_gradient_within_reference_derived_floor(
                observed.values(),
                &expected.values,
                absolute_term_sums,
            );
        } else {
            assert_binary32_bits(observed.values(), &expected.values);
        }
    }
}
