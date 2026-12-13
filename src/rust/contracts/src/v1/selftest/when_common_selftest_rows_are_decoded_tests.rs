//! Representation controls sourced from the governed common inventory, not runtime answers.

use super::{DEFINITIONS, decode_common_selftest_rows};
use crate::v1::{ProtocolJsonValue, canonicalize_protocol_json};

#[test]
fn should_embed_current_inventory_when_the_generated_entrypoint_is_read()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the stable generator-owned manifest entrypoint.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/conformance/selftest-fixtures/manifest.json");
    // When: the source entrypoint is read independently of the compiled resource.
    let bytes = std::fs::read(path)?;
    // Then: this build contains exactly that entrypoint, without a second fingerprint.
    assert_eq!(bytes, super::SELFTEST_BUILD_INVENTORY);
    Ok(())
}

// Authored digest-shaped identifiers exercise representation only, not stored numerical answers.
const IDENTITIES: [(&str, &str); 4] = [
    (
        "0000000000000000000000000000000000000000000000000000000000000000",
        "1111111111111111111111111111111111111111111111111111111111111111",
    ),
    (
        "2222222222222222222222222222222222222222222222222222222222222222",
        "3333333333333333333333333333333333333333333333333333333333333333",
    ),
    (
        "4444444444444444444444444444444444444444444444444444444444444444",
        "5555555555555555555555555555555555555555555555555555555555555555",
    ),
    (
        "6666666666666666666666666666666666666666666666666666666666666666",
        "7777777777777777777777777777777777777777777777777777777777777777",
    ),
];

#[test]
fn should_decode_governed_common_rows_without_claiming_a_complete_roster()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: all four exact rows copied from the governed development inventory.
    let value = fixture();
    // When: the representation decoder receives the complete common subset.
    let rows = decode_common_selftest_rows(&value)?;
    // Then: identities survive without an execution verdict or engine roster digest.
    assert_eq!(rows.len(), 4);
    for ((row, definition), identities) in rows.iter().zip(DEFINITIONS).zip(IDENTITIES) {
        assert_eq!(row.fixture_id(), definition.0);
        assert_eq!(row.contract_id(), definition.1);
        assert_eq!(row.input_sha256(), identities.0);
        assert_eq!(row.expected_sha256(), identities.1);
    }
    assert!(!canonicalize_protocol_json(&value)?.is_empty());
    Ok(())
}

#[test]
fn should_refuse_missing_duplicate_reordered_and_foreign_common_definitions()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a lawful common subset and structural/definition mutations.
    let ProtocolJsonValue::Array(rows) = fixture() else {
        return Err("test fixture shape invalid".into());
    };
    let mut missing = rows.to_vec();
    missing.pop();
    let mut duplicate = rows.to_vec();
    duplicate[1] = duplicate[0].clone();
    let mut reordered = rows.to_vec();
    reordered.swap(0, 1);
    let mut extra = rows.to_vec();
    extra.push(rows[0].clone());
    // When: each mutation is decoded as a candidate common subset.
    for candidate in [missing, duplicate, reordered, extra] {
        // Then: cardinality and exact definition order cannot be weakened.
        assert!(decode_common_selftest_rows(&ProtocolJsonValue::Array(candidate.into())).is_err());
    }
    assert!(decode_common_selftest_rows(&ProtocolJsonValue::Null).is_err());
    Ok(())
}

#[test]
fn should_refuse_open_duplicate_null_and_noncanonical_fixture_members()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a complete common subset with one altered row field.
    for (field_name, replacement) in [
        ("purpose", string("diagnostic_only")),
        ("contract_id", string("kamerton:foreign:1.0")),
        ("input_sha256", string("")),
        ("input_sha256", string(&"A".repeat(64))),
        ("input_sha256", ProtocolJsonValue::Null),
        (
            "comparison",
            object(vec![
                ("kind", string("numerical")),
                ("expected_sha256", string(IDENTITIES[0].1)),
            ]),
        ),
        (
            "comparison",
            object(vec![
                ("kind", string("exact_bytes")),
                ("expected_sha256", string("bad")),
            ]),
        ),
        (
            "comparison",
            object(vec![
                ("kind", string("exact_bytes")),
                ("kind", string("exact_bytes")),
            ]),
        ),
    ] {
        let ProtocolJsonValue::Array(mut rows) = fixture() else {
            return Err("test fixture shape invalid".into());
        };
        let ProtocolJsonValue::Object(fields) = &mut rows[0] else {
            return Err("test fixture shape invalid".into());
        };
        for (name, value) in fields {
            if name.as_ref() == field_name {
                *value = replacement.clone();
            }
        }
        // When: each altered definition or malformed identity enters the common-row decoder.
        // Then: no mutation is admitted as an exact common fixture definition.
        assert!(decode_common_selftest_rows(&ProtocolJsonValue::Array(rows)).is_err());
    }
    for extra_name in ["unknown", "purpose"] {
        let ProtocolJsonValue::Array(mut rows) = fixture() else {
            return Err("test fixture shape invalid".into());
        };
        let ProtocolJsonValue::Object(fields) = &rows[0] else {
            return Err("test fixture shape invalid".into());
        };
        let mut fields = fields.to_vec();
        fields.push((extra_name.into(), string("dtype_scalar_conversion_kat")));
        rows[0] = ProtocolJsonValue::Object(fields.into());
        assert!(decode_common_selftest_rows(&ProtocolJsonValue::Array(rows)).is_err());
    }
    Ok(())
}

fn fixture() -> ProtocolJsonValue {
    ProtocolJsonValue::Array(
        DEFINITIONS
            .into_iter()
            .zip(IDENTITIES)
            .map(|((fixture_id, contract), (input, expected))| {
                object(vec![
                    ("fixture_id", string(fixture_id)),
                    ("purpose", string(fixture_id)),
                    ("contract_id", string(contract)),
                    ("input_sha256", string(input)),
                    (
                        "comparison",
                        object(vec![
                            ("kind", string("exact_bytes")),
                            ("expected_sha256", string(expected)),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

fn string(value: &str) -> ProtocolJsonValue {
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
