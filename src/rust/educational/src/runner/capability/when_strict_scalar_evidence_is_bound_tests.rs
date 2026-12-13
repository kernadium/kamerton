//! Producer/reader strict-scalar joins preserve the complete real host assessment, not guessed pass bits.

use super::capability_evidence_test_support::{
    PRODUCER_SHA256, given_product, producer_argv, reauthenticate,
};
use super::{
    super::{json_parser, snapshot::report_value},
    capability_evidence_verification::verify,
    capability_result, capability_strict_scalar,
};
use kamerton_contracts::v1::{
    CapabilitiesResult, CapabilityEvidenceReference, CapabilityEvidenceValues,
    CapabilityPredicateRow, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;
use std::error::Error;
type TestResult = Result<(), Box<dyn Error>>;
const ID: &str = "rust_educational.cpu_scalar.project_owned_scalar.execution_environment_strict_scalar_semantics";

#[test]
fn should_bind_all_finite_logarithm_constants_to_the_retained_version_four_fixture() -> TestResult {
    // Given: the included authenticated v4 fixture, decoded only by the runner's JSON reader.
    let fixture = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
    ));
    let document = json_parser::parse_json(fixture)?;
    assert_eq!(
        report_value::text(report_value::field(&document, "schema_version")?)?,
        "kamerton.strict-math-kats.v1"
    );
    let operations = report_value::field(&document, "operations")?;
    let rows = report_value::array(report_value::field(operations, "log32")?)?;
    // When: every finite-output row is decoded in its retained order without skipping an input.
    let mut observed = Vec::new();
    for row in rows {
        let expected = report_value::field(row, "expected")?;
        if report_value::text(report_value::field(expected, "class")?)? == "finite" {
            let input = report_value::text(report_value::field(row, "input_bits")?)?;
            let output = report_value::text(report_value::field(expected, "bits")?)?;
            observed.push((
                u32::from_str_radix(input, 16)?,
                u32::from_str_radix(output, 16)?,
            ));
        }
    }
    // Then: the complete twelve-row sequence is exactly the PRNG's unchanged numerical constants.
    assert_eq!(
        observed.as_slice(),
        crate::random_number_generation::StrictNormalMath::finite_logarithm_rows()
    );
    Ok(())
}

#[test]
fn should_publish_all_existing_assessment_fields_and_actual_twenty_five_witnesses() -> TestResult {
    // Given: a genuine production query and its complete private captured host observations.
    let product = given_product()?;
    let document = json_parser::parse_json(&product.evidence_bytes)?;
    let registry = capability_result::registry()?;
    // When: the strict predicate is joined to the installed assessment-v1 binding recipe.
    let identity = sha256_hex(
        &capability_strict_scalar::binding_preimage(&product.snapshot, registry.require(ID)?)
            .map_err(|error| format!("{error:?}"))?,
    );
    let row = product
        .result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == ID)
        .ok_or("strict predicate absent")?;
    // Then: all eight required fields exist and every real bit pattern remains retained.
    for field in [
        "device_key",
        "assessment_identity",
        "battery_revision",
        "executed_runtime_identity",
        "fixture_identity",
        "predicate_id",
        "predicate_value",
        "witness_results",
    ] {
        report_value::field(&document, field)?;
    }
    assert_eq!(
        row.evidence_reference()
            .ok_or("proven evidence absent")?
            .query_id(),
        Some(identity.as_str())
    );
    assert_ne!(identity, product.evidence_reference.sha256());
    let witnesses = report_value::array(report_value::field(&document, "witness_results")?)?;
    assert_eq!(witnesses.len(), 25);
    let fields = capability_strict_scalar::fields(&product.snapshot, registry.require(ID)?)
        .map_err(|error| format!("{error:?}"))?;
    let (_, expected) = fields
        .iter()
        .find(|(name, _)| *name == "witness_results")
        .ok_or("witness projection absent")?;
    assert_eq!(
        canonicalize_protocol_json(&ProtocolJsonValue::Array(witnesses.to_vec().into()))?,
        canonicalize_protocol_json(expected)?
    );
    assert!(verify(
        &product.evidence_bytes,
        &product.evidence_reference,
        &product.result,
        PRODUCER_SHA256,
        &producer_argv(),
        &product.snapshot
    ));
    Ok(())
}

#[test]
fn should_frame_existing_registration_fixture_and_ordered_observations_without_substitution()
-> TestResult {
    // Given: a real query, the installed registration, and its authenticated fixture projection.
    let product = given_product()?;
    let registry = capability_result::registry()?;
    let registration = registry.require(ID)?;
    let document = json_parser::parse_json(&product.evidence_bytes)?;
    let fixture = report_value::field(&document, "fixture_identity")?;
    let expected = [
        "strict_scalar_semantics_assessment_v1",
        registration.predicate_kind(),
        registration.predicate_id(),
        registration.evaluation_classification(),
        registration.provider_route_id(),
        registration.unsupported_reason_code(),
        report_value::text(report_value::field(&document, "battery_revision")?)?,
        report_value::text(report_value::field(&document, "executed_runtime_identity")?)?,
        report_value::text(report_value::field(fixture, "source_path")?)?,
        report_value::text(report_value::field(fixture, "byte_count")?)?,
        report_value::text(report_value::field(fixture, "sha256")?)?,
        report_value::text(report_value::field(fixture, "schema_version")?)?,
    ];
    // When: the assessment-v1 preimage is decoded independently of its writer.
    let bytes = capability_strict_scalar::binding_preimage(&product.snapshot, registration)
        .map_err(|error| format!("{error:?}"))?;
    let mut remaining = bytes.as_slice();
    for text in expected {
        let (extent, tail) = remaining.split_at(4);
        let count = usize::try_from(u32::from_be_bytes(extent.try_into()?))?;
        let (actual, tail) = tail.split_at(count);
        assert_eq!(actual, text.as_bytes());
        remaining = tail;
    }
    // Then: every ordinal and bit pair is retained in big-endian order, followed by the engine value.
    for (ordinal, witness) in
        (0_u32..).zip(product.snapshot.strict_scalar_assessment()?.witnesses())
    {
        let (actual, tail) = remaining.split_at(20);
        assert_eq!(&actual[..4], ordinal.to_be_bytes());
        assert_eq!(&actual[4..12], witness.expected_bits.to_be_bytes());
        assert_eq!(&actual[12..20], witness.observed_bits.to_be_bytes());
        remaining = tail;
    }
    assert_eq!(
        remaining,
        [u8::from(
            product.snapshot.strict_scalar_semantics_supported()
        )]
    );
    Ok(())
}

#[rstest::rstest]
#[case::missing_assessment("missing_assessment")]
#[case::old_evidence_schema("old_schema")]
#[case::foreign_assessment("assessment_identity")]
#[case::foreign_battery("battery_revision")]
#[case::foreign_runtime("executed_runtime_identity")]
#[case::foreign_fixture_digest("fixture_sha256")]
#[case::foreign_fixture_extent("fixture_byte_count")]
#[case::foreign_fixture_schema("fixture_schema_version")]
#[case::foreign_fixture_path("fixture_source_path")]
#[case::missing_witness("missing_witness")]
#[case::reordered_witness("reordered_witness")]
#[case::foreign_expected_bits("expected_bits")]
#[case::foreign_observed_bits("observed_bits")]
#[case::foreign_pass_flag("passed")]
#[case::foreign_witness_identity("witness_id")]
fn should_refuse_reauthenticated_assessment_substitutions(#[case] fault: &str) -> TestResult {
    // Given: one canonical private product and an independent complete-assessment mutation.
    let product = given_product()?;
    let mut document = json_parser::parse_json(&product.evidence_bytes)?;
    mutate(&mut document, fault)?;
    let altered = canonicalize_protocol_json(&document)?;
    let (artifact, result) = reauthenticate(&product, &altered)?;
    // When: correct new extent and digest are joined against the original captured observations.
    let accepted = verify(
        &altered,
        &artifact,
        &result,
        PRODUCER_SHA256,
        &producer_argv(),
        &product.snapshot,
    );
    // Then: structural validity and reauthentication cannot substitute any actual assessment fact.
    assert!(!accepted, "{fault}");
    Ok(())
}

fn mutate(document: &mut ProtocolJsonValue, fault: &str) -> TestResult {
    if fault == "old_schema" {
        *member(document, "schema")? =
            ProtocolJsonValue::String("kamerton.rust_capability_evidence/v2".into());
    } else if fault == "missing_assessment" {
        let ProtocolJsonValue::Object(fields) = document else {
            return Err("object absent".into());
        };
        *fields = fields
            .iter()
            .filter(|(name, _)| name.as_ref() != "assessment_identity")
            .cloned()
            .collect();
    } else if let Some(field) = fault.strip_prefix("fixture_") {
        *member(member(document, "fixture_identity")?, field)? =
            ProtocolJsonValue::String("foreign".into());
    } else if matches!(
        fault,
        "assessment_identity" | "battery_revision" | "executed_runtime_identity"
    ) {
        *member(document, fault)? = ProtocolJsonValue::String("foreign".into());
    } else {
        let ProtocolJsonValue::Array(rows) = member(document, "witness_results")? else {
            return Err("witnesses absent".into());
        };
        match fault {
            "missing_witness" => *rows = rows[..24].to_vec().into(),
            "reordered_witness" => rows.swap(0, 1),
            "passed" => *member(&mut rows[0], fault)? = ProtocolJsonValue::Boolean(false),
            _ => {
                *member(&mut rows[0], fault)? = ProtocolJsonValue::String("0000000000000001".into())
            }
        }
    }
    Ok(())
}

fn member<'a>(
    value: &'a mut ProtocolJsonValue,
    name: &str,
) -> Result<&'a mut ProtocolJsonValue, Box<dyn Error>> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err("object absent".into());
    };
    fields
        .iter_mut()
        .find(|(key, _)| key.as_ref() == name)
        .map(|(_, value)| value)
        .ok_or_else(|| "member absent".into())
}

#[rstest::rstest]
#[case::old_provider_digest("provider")]
#[case::artifact_digest("artifact")]
#[case::foreign_assessment_digest("foreign")]
fn should_refuse_query_identity_that_is_not_the_complete_assessment(
    #[case] fault: &str,
) -> TestResult {
    // Given: a real assessment row relabeled with a valid but unrelated SHA-256 query identity.
    let product = given_product()?;
    let registry = capability_result::registry()?;
    let mut rows = product.result.predicate_rows().to_vec();
    let index = rows
        .iter()
        .position(|row| row.predicate_id() == ID)
        .ok_or("strict predicate absent")?;
    let row = &rows[index];
    let query = match fault {
        "provider" => {
            sha256_hex(crate::random_number_generation::StrictNormalMath::IDENTITY.as_bytes())
        }
        "artifact" => product.evidence_reference.sha256().to_owned(),
        _ => "0".repeat(64),
    };
    let reference = row.evidence_reference().ok_or("proven evidence absent")?;
    let values = CapabilityEvidenceValues {
        evidence_path: reference.evidence_path().into(),
        evidence_media_type: reference.evidence_media_type().into(),
        evidence_byte_count: reference.evidence_byte_count().into(),
        evidence_sha256: reference.evidence_sha256().into(),
        evidence_json_pointer: reference.evidence_json_pointer().into(),
        producer_argv: reference.producer_argv().into(),
        producer_identity_sha256: reference.producer_identity_sha256().into(),
    };
    let evidence =
        CapabilityEvidenceReference::runtime_query(values, query, row.device_key().clone())?;
    rows[index] = CapabilityPredicateRow::new(
        row.device_key().clone(),
        ID,
        row.predicate_value(),
        evidence,
        &registry,
    )?;
    let result = CapabilitiesResult::new(
        product.result.dtype_denominator_id(),
        product.result.selftest_fixture_roster_sha256(),
        product.result.device_rows().to_vec(),
        rows,
        super::training_state_residency::declared()?,
        &registry,
    )?;
    // When: the complete report is joined to its actual retained evidence and captured assessment.
    let accepted = verify(
        &product.evidence_bytes,
        &product.evidence_reference,
        &result,
        PRODUCER_SHA256,
        &producer_argv(),
        &product.snapshot,
    );
    // Then: neither provider nor artifact hashing replaces the assessment identity.
    assert!(!accepted, "{fault}");
    Ok(())
}
