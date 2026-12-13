//! CubeCL consumer proofs for shared Rust-family configuration facade operations.

use super::{
    parse_configuration, plan_parameter_shapes, serialize_configuration, validate_configuration,
};
use kamerton_configuration::test_support::consumer_contract::{
    assert_canonical_serialization, assert_parameter_planning, assert_parse_authentication,
    assert_typed_validation,
};

#[test]
fn should_authenticate_and_parse_when_cubecl_consumes_shared_configuration() {
    // Given: the shared exact training fixture and its authenticated identity.
    // When: CubeCL supplies its real parse facade operations.
    // Then: the shared contract asserts accepted bytes and authentication refusal.
    assert_parse_authentication(parse_configuration);
}

#[test]
fn should_materialize_typed_values_when_cubecl_consumes_shared_configuration_validation() {
    // Given: the shared exact training fixture and its authenticated identity.
    // When: CubeCL supplies its real parse and validation facade operations.
    // Then: the shared contract asserts typed values and unchanged canonical bytes.
    assert_typed_validation(parse_configuration, validate_configuration);
}

#[test]
fn should_emit_canonical_bytes_when_cubecl_consumes_shared_configuration_serialization() {
    // Given: the shared exact training fixture and its authenticated identity.
    // When: CubeCL supplies its real parse, validation and serialization facade operations.
    // Then: the shared contract asserts byte-exact reconstruction of the typed record.
    assert_canonical_serialization(
        parse_configuration,
        validate_configuration,
        serialize_configuration,
    );
}

#[test]
fn should_derive_canonical_inventory_when_cubecl_consumes_shared_parameter_planning() {
    // Given: the shared exact training fixture and its authenticated identity.
    // When: CubeCL supplies its real parse, validation and parameter planning facade operations.
    // Then: the shared contract asserts GRAPH-001 counts, order and boundary shapes.
    assert_parameter_planning(
        parse_configuration,
        validate_configuration,
        plan_parameter_shapes,
    );
}
