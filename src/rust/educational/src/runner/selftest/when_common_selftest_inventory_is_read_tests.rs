//! Existing rust_educational JSON boundary consuming the governed current inventory.

use kamerton_contracts::v1::{canonicalize_protocol_json, decode_common_selftest_rows};
use kamerton_cryptography::sha256_hex;

const INVENTORY: &[u8] = kamerton_contracts::v1::SELFTEST_BUILD_INVENTORY;

#[test]
fn should_decode_actual_governed_common_inventory_without_publishing_its_digest()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact retained current bytes, not a current engine/build declaration.

    // When: rust_educational's existing strict parser feeds the shared common representation decoder.
    let document = super::super::json_parser::parse_json(INVENTORY)?;
    assert_eq!(canonicalize_protocol_json(&document)?, INVENTORY);
    let rows = decode_common_selftest_rows(super::super::snapshot::report_value::field(
        &document,
        "common_rows",
    )?)?;

    // Then: all four inputs/answers join retained artifacts, without treating this as the roster.
    let artifacts = super::super::snapshot::report_value::array(
        super::super::snapshot::report_value::field(&document, "artifacts")?,
    )?;
    for row in rows {
        for digest in [row.input_sha256(), row.expected_sha256()] {
            let contract = if row.fixture_id() == "initialization_kat" {
                if digest == row.input_sha256() {
                    "kamerton:engine_protocol:1.0"
                } else {
                    "kamerton:tensorpack:1.0"
                }
            } else {
                row.contract_id()
            };
            let mut matches = 0;
            for artifact in artifacts {
                if super::super::snapshot::report_value::digest(
                    super::super::snapshot::report_value::field(artifact, "sha256")?,
                )? == digest
                {
                    assert_eq!(
                        super::super::snapshot::report_value::text(
                            super::super::snapshot::report_value::field(artifact, "contract_id")?
                        )?,
                        contract
                    );
                    matches += 1;
                }
            }
            assert_eq!(matches, 1);
        }
    }
    assert_ne!(
        super::super::capability::capability_result::declared_selftest_roster_sha256()?,
        Some(sha256_hex(INVENTORY))
    );
    Ok(())
}

#[test]
fn should_not_mistake_inventory_or_route_source_array_for_common_roster_rows()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the same authenticated development inventory with separate route-source metadata.
    let document = super::super::json_parser::parse_json(INVENTORY)?;
    let route_sources = super::super::snapshot::report_value::field(&document, "route_sources")?;

    // When: the complete inventory and separate case references enter the common-row decoder.
    // Then: neither source can substitute for the exact common roster rows.
    assert!(decode_common_selftest_rows(&document).is_err());
    assert!(decode_common_selftest_rows(route_sources).is_err());
    Ok(())
}

#[test]
fn should_refuse_unknown_common_names_when_current_inventory_is_read()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: current common rows with one unsupported semantic fixture name.
    let document = super::super::json_parser::parse_json(INVENTORY)?;
    let mut rows = super::super::snapshot::report_value::field(&document, "common_rows")?.clone();
    let kamerton_contracts::v1::ProtocolJsonValue::Array(entries) = &mut rows else {
        return Err("common rows absent".into());
    };
    let kamerton_contracts::v1::ProtocolJsonValue::Object(fields) = &mut entries[0] else {
        return Err("common row absent".into());
    };
    let (_, name) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "fixture_id")
        .ok_or("fixture id absent")?;
    *name = kamerton_contracts::v1::ProtocolJsonValue::String("foreign_fixture".into());
    // When: the same current decoder receives the independently mutated semantic row.
    let result = decode_common_selftest_rows(&rows);
    // Then: a foreign name cannot become a common observation.
    assert!(result.is_err());
    Ok(())
}
