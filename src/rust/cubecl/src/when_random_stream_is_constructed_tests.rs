//! CubeCL consumer proofs for shared Rust-family immutable stream construction.

use super::construct_stream;
use kamerton_determinism::test_support::{
    assert_assigned_streams_retained, assert_unassigned_streams_refused,
};

#[test]
fn should_retain_values_when_cubecl_consumes_assigned_stream_identities() {
    // Given: every boundary or sparse stream assignment and one nonzero seed.
    // When: CubeCL supplies its real construct_stream facade operation.
    // Then: every stream preserves its exact registered identity and seed.
    assert_assigned_streams_retained(construct_stream);
}

#[test]
fn should_refuse_identity_when_cubecl_consumes_unassigned_stream_identities() {
    // Given: representative gaps and each first value beyond a closed assignment.
    // When: CubeCL validates each identity before constructing a stream value.
    // Then: every gap returns the exact typed identity without exposing a stream.
    assert_unassigned_streams_refused(construct_stream);
}
