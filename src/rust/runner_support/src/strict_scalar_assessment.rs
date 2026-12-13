//! Shared evidence framing over engine-executed scalar observations; no numerical evaluation.

/// Scalar-evidence framing could not be represented.
#[derive(Debug)]
pub struct CapabilityProductError;
use kamerton_contracts::v1::{
    CapabilityPredicateRegistration, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;

/// Existing strict environment predicate kind.
pub const KIND: &str = "execution_environment_strict_scalar_semantics";
const BATTERY_REVISION: &str = "strict_scalar_semantics_battery_v1";
const FIXTURE_PATH: &str = "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json";
const FIXTURE_SCHEMA: &str = "kamerton.strict-math-kats.v1";
const FIXTURE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
));
const WITNESS_IDS: [&str; 25] = [
    "binary64_operation_store",
    "binary32_operation_store",
    "plain_multiply_add_binary64",
    "explicit_fused_multiply_add_binary64",
    "plain_square_sum_binary32",
    "explicit_fused_square_sum_binary32",
    "round_to_nearest_even_lower",
    "round_to_nearest_even_upper",
    "divide_one_third",
    "divide_minimum_subnormal_tie_to_zero",
    "divide_minimum_subnormal_tie_to_even",
    "square_root_minimum_subnormal",
    "square_root_below_one",
    "log_minimum_subnormal",
    "log_maximum_subnormal",
    "log_minimum_normal",
    "log_minimum_normal_successor",
    "log_one_half",
    "log_inverse_square_root_two",
    "log_one_predecessor",
    "log_one",
    "log_one_successor",
    "log_two",
    "log_ten_successor",
    "log_maximum_finite",
];

/// Frames the exact ordered battery observations and actual compiled fixture identity.
///
/// # Errors
/// Refuses unrepresentable framing; the complete battery size is enforced by the array type.
pub fn binding_preimage(
    witnesses: &[(u64, u64); 25],
    supported: bool,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<u8>, CapabilityProductError> {
    let fixture_sha256 = sha256_hex(FIXTURE);
    let mut bytes = Vec::new();
    for text in [
        "strict_scalar_semantics_assessment_v1",
        registration.predicate_kind(),
        registration.predicate_id(),
        registration.evaluation_classification(),
        registration.provider_route_id(),
        registration.unsupported_reason_code(),
        BATTERY_REVISION,
        runtime_identity,
        FIXTURE_PATH,
        &FIXTURE.len().to_string(),
        &fixture_sha256,
        FIXTURE_SCHEMA,
    ] {
        let count = u32::try_from(text.len()).map_err(|_| CapabilityProductError)?;
        bytes.extend_from_slice(&count.to_be_bytes());
        bytes.extend_from_slice(text.as_bytes());
    }
    for (ordinal, row) in (0_u32..).zip(witnesses) {
        bytes.extend_from_slice(&ordinal.to_be_bytes());
        bytes.extend_from_slice(&row.0.to_be_bytes());
        bytes.extend_from_slice(&row.1.to_be_bytes());
    }
    bytes.push(u8::from(supported));
    Ok(bytes)
}

/// Hashes the exact executed assessment, not a requested execution mode.
///
/// # Errors
/// Refuses invalid witness framing.
pub fn identity(
    witnesses: &[(u64, u64); 25],
    supported: bool,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<String, CapabilityProductError> {
    Ok(sha256_hex(&binding_preimage(
        witnesses,
        supported,
        runtime_identity,
        registration,
    )?))
}

/// Projects the existing strict-scalar evidence members without choosing a route.
///
/// # Errors
/// Refuses unrepresentable witness framing.
pub fn fields(
    witnesses: &[(u64, u64); 25],
    supported: bool,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<(&'static str, ProtocolJsonValue)>, CapabilityProductError> {
    let rows = witnesses
        .iter()
        .zip(WITNESS_IDS)
        .map(|(row, id)| {
            object(vec![
                ("witness_id", string(id)),
                ("expected_bits", string(format!("{:016x}", row.0))),
                ("observed_bits", string(format!("{:016x}", row.1))),
                ("passed", ProtocolJsonValue::Boolean(row.0 == row.1)),
            ])
        })
        .collect();
    Ok(vec![
        (
            "assessment_identity",
            string(identity(
                witnesses,
                supported,
                runtime_identity,
                registration,
            )?),
        ),
        ("battery_revision", string(BATTERY_REVISION)),
        ("executed_runtime_identity", string(runtime_identity)),
        (
            "fixture_identity",
            object(vec![
                ("source_path", string(FIXTURE_PATH)),
                ("byte_count", string(FIXTURE.len().to_string())),
                ("sha256", string(sha256_hex(FIXTURE))),
                ("schema_version", string(FIXTURE_SCHEMA)),
            ]),
        ),
        ("witness_results", ProtocolJsonValue::Array(rows)),
    ])
}

/// Returns whether `evidence` contains every expected member with identical canonical JSON bytes.
#[must_use]
pub fn matches_fields(
    evidence: &ProtocolJsonValue,
    expected: &[(&'static str, ProtocolJsonValue)],
) -> bool {
    let Some(members) = evidence.object_members() else {
        return false;
    };
    expected.iter().all(|(name, value)| {
        members
            .iter()
            .find(|(actual, _)| actual.as_ref() == *name)
            .is_some_and(|(_, actual)| {
                match (
                    canonicalize_protocol_json(actual),
                    canonicalize_protocol_json(value),
                ) {
                    (Ok(actual), Ok(expected)) => actual == expected,
                    _ => false,
                }
            })
    })
}

fn string(value: impl Into<Box<str>>) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.into())
}

fn object(fields: Vec<(&str, ProtocolJsonValue)>) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        fields
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect(),
    )
}
