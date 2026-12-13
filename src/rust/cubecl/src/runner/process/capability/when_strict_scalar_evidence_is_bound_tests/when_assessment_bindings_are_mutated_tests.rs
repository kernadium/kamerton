//! Authenticated bytes still require the actual ordered readback and assessment query identity.

use super::*;
use kamerton_contracts::v1::{
    CapabilitiesResult, CapabilityEvidenceReference, CapabilityEvidenceValues,
    CapabilityPredicateRow,
};

#[rstest]
#[case::provider_hash(0)]
#[case::artifact_hash(1)]
#[case::foreign_assessment(2)]
fn should_refuse_a_result_when_its_query_identity_substitutes_for_the_captured_assessment(
    #[case] substitution: u8,
) -> TestResult {
    // Given: authentic evidence and a result whose strict query identity alone is replaced.
    let argv = producer_argv();
    let (bytes, artifact, result, snapshot) = host_product(&argv)?;
    let registry = capability_registry::registry()?;
    let query = match substitution {
        0 => sha256_hex(StrictNormalMath::IDENTITY.as_bytes()),
        1 => artifact.sha256().to_owned(),
        _ => "f".repeat(64),
    };
    // When: the otherwise lawful typed result binds this substituted runtime query.
    let mut rows = Vec::new();
    for row in result.predicate_rows() {
        if registry.require(row.predicate_id())?.predicate_kind()
            != capability_registry::STRICT_SCALAR
        {
            rows.push(row.clone());
            continue;
        }
        let original = row.evidence_reference().ok_or("proven evidence absent")?;
        let values = CapabilityEvidenceValues {
            evidence_path: original.evidence_path().into(),
            evidence_media_type: original.evidence_media_type().into(),
            evidence_byte_count: original.evidence_byte_count().into(),
            evidence_sha256: original.evidence_sha256().into(),
            evidence_json_pointer: original.evidence_json_pointer().into(),
            producer_argv: argv.clone(),
            producer_identity_sha256: PRODUCER_SHA256.into(),
        };
        let evidence = CapabilityEvidenceReference::runtime_query(
            values,
            query.as_str(),
            result.device_rows()[0].device_key().clone(),
        )?;
        rows.push(CapabilityPredicateRow::new(
            row.device_key().clone(),
            row.predicate_id(),
            row.predicate_value(),
            evidence,
            &registry,
        )?);
    }
    let changed = CapabilitiesResult::new(
        result.dtype_denominator_id(),
        result.selftest_fixture_roster_sha256(),
        result.device_rows().to_vec(),
        rows,
        super::super::training_state_residency::declared()?,
        &registry,
    )?;
    let producer = capability_result::CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    // Then: provider identity, artifact identity and foreign assessment identity are never interchangeable.
    assert!(!capability_verification::verify(
        &bytes, &artifact, &changed, producer, &snapshot
    ));
    Ok(())
}

#[rstest]
#[case::expected_bits("expected_bits")]
#[case::observed_bits("observed_bits")]
#[case::witness_identity("witness_id")]
#[case::pass_flag("passed")]
#[case::row_order("row_order")]
#[case::row_count("row_count")]
fn should_refuse_validly_shaped_evidence_when_a_retained_witness_binding_changes(
    #[case] member: &str,
) -> TestResult {
    // Given: a real capture and valid JSON witness objects whose outer artifact is reauthenticated.
    let argv = producer_argv();
    let (bytes, _, _, snapshot) = host_product(&argv)?;
    let ProtocolJsonValue::Object(mut members) = json_parser::parse_json(&bytes)? else {
        return Err("object absent".into());
    };
    let (_, witnesses) = members
        .iter_mut()
        .find(|(key, _)| key.as_ref() == "witness_results")
        .ok_or("rows absent")?;
    let ProtocolJsonValue::Array(rows) = witnesses else {
        return Err("array absent".into());
    };
    // When: one actual result, witness name, flag, order or count changes without changing the capture.
    match member {
        "row_order" => rows.swap(0, 1),
        "row_count" => *rows = rows[..24].to_vec().into(),
        _ => {
            let ProtocolJsonValue::Object(fields) = &mut rows[0] else {
                return Err("row object absent".into());
            };
            let (_, value) = fields
                .iter_mut()
                .find(|(key, _)| key.as_ref() == member)
                .ok_or("member absent")?;
            *value = if member == "passed" {
                ProtocolJsonValue::Boolean(false)
            } else {
                ProtocolJsonValue::String(
                    if member == "witness_id" {
                        "foreign"
                    } else {
                        "0000000000000001"
                    }
                    .into(),
                )
            };
        }
    }
    let changed = canonicalize_protocol_json(&ProtocolJsonValue::Object(members))?;
    let artifact = reference(&changed);
    let producer = capability_result::CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    let result = capability_result::compose(
        &snapshot,
        device(&snapshot)?,
        &artifact,
        producer,
        &capability_registry::registry()?,
        &super::super::declared_selftest::digest()?,
    )?;
    // Then: exact original observations are required even with valid shape and freshly authenticated bytes.
    assert!(!capability_verification::verify(
        &changed, &artifact, &result, producer, &snapshot
    ));
    Ok(())
}
