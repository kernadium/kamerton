//! Focused contract, ownership, and known-answer tests for CubeCL direct tensor conversion.

use kamerton_device_support::test_support::{
    assert_tensor_conversion_borrows_source, assert_tensor_conversion_matches_frozen_bits,
    assert_tensor_conversion_refuses_invalid_source,
    assert_tensor_conversion_refuses_late_overflow, assert_tensor_conversion_returns_fresh_storage,
};

use super::{CubeClTensorConversionTarget, bf16, convert_tensor};

#[test]
fn should_borrow_source_when_tensor_conversion_request_is_constructed() {
    // Given: CubeCL's direct tensor-conversion target mapping.
    // When: a valid canonical binary64 request is constructed.
    // Then: shape and storage remain borrowed with the exact route identity.
    assert_tensor_conversion_borrows_source::<CubeClTensorConversionTarget>();
}

#[test]
fn should_refuse_exact_source_when_tensor_conversion_request_is_invalid() {
    // Given: short and nonfinite binary64 sources entering CubeCL's host boundary.
    // When: request construction validates extent and finiteness.
    // Then: exact CubeCL extent and logical-index refusals are returned before allocation.
    assert_tensor_conversion_refuses_invalid_source::<CubeClTensorConversionTarget>();
}

#[test]
fn should_match_frozen_bits_when_both_tensor_conversion_routes_execute() {
    // Given: CubeCL's direct tensor-conversion entry point and bfloat16 bit accessor.
    // When: both fp32 and bf16 direct-RNE routes execute on frozen midpoint witnesses.
    // Then: bits, metadata, route disclosure, and zero materialization match.
    assert_tensor_conversion_matches_frozen_bits(convert_tensor, bf16::to_bits);
}

#[test]
fn should_return_fresh_storage_when_tensor_conversion_repeats() {
    // Given: CubeCL's direct tensor-conversion entry point.
    // When: two independent conversions execute from the same borrowed source.
    // Then: equal outputs own separate allocations and the source remains unchanged.
    assert_tensor_conversion_returns_fresh_storage(convert_tensor);
}

#[test]
fn should_publish_no_values_when_late_tensor_conversion_result_overflows() {
    // Given: CubeCL's direct tensor-conversion entry point and a late bfloat16 overflow witness.
    // When: direct conversion reaches the late overflowing element.
    // Then: only CubeCL's nonfinite-materialized refusal escapes with no partial values.
    assert_tensor_conversion_refuses_late_overflow(convert_tensor);
}
