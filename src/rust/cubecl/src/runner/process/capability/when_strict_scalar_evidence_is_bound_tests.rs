//! Complete captured scalar observations bind to the installed fixture and registration.

use super::when_capability_results_are_composed_tests::{
    PRODUCER_SHA256, device, host_product, producer_argv, reference,
};
use super::{
    capability_evidence, capability_registry, capability_result, capability_strict_scalar,
    capability_verification, json_parser,
};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;
use kamerton_determinism::{StrictNormalMath, StrictScalarAssessment};
use rstest::rstest;
use std::error::Error;
type TestResult = Result<(), Box<dyn Error>>;
#[path = "when_strict_scalar_evidence_is_bound_tests/when_assessment_bindings_are_mutated_tests.rs"]
mod when_assessment_bindings_are_mutated_tests;

fn field<'a>(
    value: &'a ProtocolJsonValue,
    name: &str,
) -> Result<&'a ProtocolJsonValue, Box<dyn Error>> {
    value
        .object_members()
        .and_then(|members| members.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or_else(|| format!("missing {name}").into())
}

fn text(value: &ProtocolJsonValue) -> Result<&str, Box<dyn Error>> {
    match value {
        ProtocolJsonValue::String(value) => Ok(value),
        _ => Err("not a string".into()),
    }
}

#[test]
fn should_bind_all_finite_logarithm_constants_to_the_retained_version_four_fixture() -> TestResult {
    // Given: the included v4 fixture, decoded exclusively by runner JSON machinery.
    let fixture = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
    ));
    let document = json_parser::parse_json(fixture)?;
    assert_eq!(
        text(field(&document, "schema_version")?)?,
        "kamerton.strict-math-kats.v1"
    );
    let operations = field(&document, "operations")?;
    let ProtocolJsonValue::Array(rows) = field(operations, "log32")? else {
        return Err("rows absent".into());
    };
    // When: every finite-output row is decoded in its original order.
    let mut observed = Vec::new();
    for row in rows {
        let expected = field(row, "expected")?;
        if text(field(expected, "class")?)? == "finite" {
            observed.push((
                u32::from_str_radix(text(field(row, "input_bits")?)?, 16)?,
                u32::from_str_radix(text(field(expected, "bits")?)?, 16)?,
            ));
        }
    }
    // Then: all twelve ordered constants match the unchanged numerical primitive leaf.
    assert_eq!(
        observed.as_slice(),
        StrictNormalMath::finite_logarithm_rows()
    );
    Ok(())
}

#[test]
fn should_bind_all_required_fields_and_original_witness_bits_when_capabilities_are_composed()
-> TestResult {
    // Given: a real CPU query and the original retained twenty-five observations.
    let argv = producer_argv();
    let (bytes, artifact, result, snapshot) = host_product(&argv)?;
    let document = json_parser::parse_json(&bytes)?;
    let id = capability_registry::predicate_id(
        snapshot.route(),
        None,
        capability_registry::STRICT_SCALAR,
    );
    let registry = capability_registry::registry()?;
    // When: the runner binds the installed fixture and exact registration to these observations.
    let registration = registry.require(&id)?;
    let identity = sha256_hex(&capability_strict_scalar::binding_preimage(
        &snapshot,
        registration,
    )?);
    let row = result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == id)
        .ok_or("row absent")?;
    // Then: all eight strict-scalar fields and all raw results are preserved; the query is not a provider hash.
    for name in [
        "device_key",
        "assessment_identity",
        "battery_revision",
        "executed_runtime_identity",
        "fixture_identity",
        "predicate_id",
        "predicate_value",
        "witness_results",
    ] {
        field(&document, name)?;
    }
    assert_eq!(document.object_members().ok_or("object absent")?.len(), 16);
    assert_eq!(
        text(field(&document, "schema")?)?,
        capability_evidence::SCHEMA
    );
    assert_eq!(
        row.evidence_reference()
            .ok_or("proven evidence absent")?
            .query_id(),
        Some(identity.as_str())
    );
    assert_ne!(identity, sha256_hex(StrictNormalMath::IDENTITY.as_bytes()));
    assert_ne!(identity, artifact.sha256());
    let ProtocolJsonValue::Array(rows) = field(&document, "witness_results")? else {
        return Err("rows absent".into());
    };
    assert_eq!(rows.len(), 25);
    for (actual, captured) in rows.iter().zip(
        snapshot
            .strict_scalar_assessment()
            .map_err(|e| format!("{e:?}"))?
            .witnesses(),
    ) {
        assert_eq!(
            text(field(actual, "expected_bits")?)?,
            format!("{:016x}", captured.expected_bits)
        );
        assert_eq!(
            text(field(actual, "observed_bits")?)?,
            format!("{:016x}", captured.observed_bits)
        );
    }
    Ok(())
}

#[rstest]
#[case::old_schema("schema", false)]
#[case::foreign_identity("assessment_identity", false)]
#[case::foreign_battery("battery_revision", false)]
#[case::foreign_runtime("executed_runtime_identity", false)]
#[case::foreign_fixture("fixture_identity", false)]
#[case::foreign_witnesses("witness_results", false)]
#[case::foreign_device("device_key", false)]
#[case::foreign_producer("producer_identity_sha256", false)]
#[case::missing_identity("assessment_identity", true)]
#[case::missing_fixture("fixture_identity", true)]
#[case::missing_witnesses("witness_results", true)]
fn should_refuse_reauthenticated_evidence_when_a_required_binding_is_missing_or_foreign(
    #[case] name: &str,
    #[case] remove: bool,
) -> TestResult {
    // Given: an actual query whose supplied evidence is independently reauthenticated after mutation.
    let argv = producer_argv();
    let (bytes, _, _, snapshot) = host_product(&argv)?;
    let ProtocolJsonValue::Object(members) = json_parser::parse_json(&bytes)? else {
        return Err("object absent".into());
    };
    let mut members = members.into_vec();
    // When: one required binding is removed or replaced; every artifact reference joins the new bytes.
    if remove {
        members.retain(|(key, _)| key.as_ref() != name);
    } else {
        let (_, value) = members
            .iter_mut()
            .find(|(key, _)| key.as_ref() == name)
            .ok_or("field absent")?;
        *value = ProtocolJsonValue::String(
            if name == "schema" {
                "kamerton.rust_cubecl_capability_evidence/v2"
            } else {
                "foreign"
            }
            .into(),
        );
    }
    let changed = canonicalize_protocol_json(&ProtocolJsonValue::Object(members.into()))?;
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
        &super::declared_selftest::digest()?,
    )?;
    // Then: valid outer authentication never substitutes for the original captured numerical binding.
    assert!(!capability_verification::verify(
        &changed, &artifact, &result, producer, &snapshot
    ));
    Ok(())
}

#[test]
fn should_frame_the_registration_fixture_and_ordered_original_bits_without_substitution()
-> TestResult {
    // Given: an actual query, its exact registration, and the retained fixture projection.
    let argv = producer_argv();
    let (bytes, _, _, snapshot) = host_product(&argv)?;
    let registry = capability_registry::registry()?;
    let id = capability_registry::predicate_id(
        snapshot.route(),
        None,
        capability_registry::STRICT_SCALAR,
    );
    let registration = registry.require(&id)?;
    let document = json_parser::parse_json(&bytes)?;
    let fixture = field(&document, "fixture_identity")?;
    let texts = [
        "strict_scalar_semantics_assessment_v1",
        registration.predicate_kind(),
        registration.predicate_id(),
        registration.evaluation_classification(),
        registration.provider_route_id(),
        registration.unsupported_reason_code(),
        text(field(&document, "battery_revision")?)?,
        text(field(&document, "executed_runtime_identity")?)?,
        text(field(fixture, "source_path")?)?,
        text(field(fixture, "byte_count")?)?,
        text(field(fixture, "sha256")?)?,
        text(field(fixture, "schema_version")?)?,
    ];
    // When: an independent reader decodes the existing big-endian length and scalar framing.
    let preimage = capability_strict_scalar::binding_preimage(&snapshot, registration)?;
    let mut rest = preimage.as_slice();
    for expected in texts {
        let count = u32::from_be_bytes(rest.get(..4).ok_or("count absent")?.try_into()?) as usize;
        rest = rest.get(4..).ok_or("frame absent")?;
        assert_eq!(rest.get(..count).ok_or("text absent")?, expected.as_bytes());
        rest = rest.get(count..).ok_or("tail absent")?;
    }
    for (ordinal, captured) in (0_u32..).zip(
        snapshot
            .strict_scalar_assessment()
            .map_err(|e| format!("{e:?}"))?
            .witnesses(),
    ) {
        assert_eq!(
            rest.get(..4).ok_or("ordinal absent")?,
            ordinal.to_be_bytes()
        );
        assert_eq!(
            rest.get(4..12).ok_or("expected absent")?,
            captured.expected_bits.to_be_bytes()
        );
        assert_eq!(
            rest.get(12..20).ok_or("observed absent")?,
            captured.observed_bits.to_be_bytes()
        );
        rest = rest.get(20..).ok_or("row tail absent")?;
    }
    // Then: the final engine-computed boolean is the only remaining byte; a different route binds differently.
    assert_eq!(
        rest,
        [u8::from(snapshot.strict_scalar_semantics_supported())]
    );
    let other = capability_registry::predicate_id(
        crate::engine::CubeClRuntimeRoute::HipAccelerator,
        None,
        capability_registry::STRICT_SCALAR,
    );
    assert_ne!(
        capability_strict_scalar::identity(&snapshot, registration)?,
        capability_strict_scalar::identity(&snapshot, registry.require(&other)?)?
    );
    Ok(())
}

#[test]
fn should_preserve_failed_observations_without_a_provider_claim_when_a_synthetic_negative_is_projected()
-> TestResult {
    // Given: an explicitly synthetic failed scalar observation, never a fabricated runtime pass.
    let argv = producer_argv();
    let (_, _, _, snapshot) = host_product(&argv)?;
    let mut rows = *snapshot
        .strict_scalar_assessment()
        .map_err(|e| format!("{e:?}"))?
        .witnesses();
    rows[0].observed_bits ^= 1;
    let failed = snapshot
        .clone()
        .with_strict_scalar_assessment(StrictScalarAssessment::new(rows));
    // When: the normal producer and reader project the complete failed captured battery.
    let bytes = capability_evidence::serialize(&failed, &device(&failed)?, PRODUCER_SHA256)?;
    let artifact = reference(&bytes);
    let producer = capability_result::CapabilityProducer {
        argv: &argv,
        sha256: PRODUCER_SHA256,
    };
    let result = capability_result::compose(
        &failed,
        device(&failed)?,
        &artifact,
        producer,
        &capability_registry::registry()?,
        &super::declared_selftest::digest()?,
    )?;
    let document = json_parser::parse_json(&bytes)?;
    // Then: the negative is complete and false/null; verification accepts only its own capture.
    assert_eq!(
        field(&document, "predicate_value")?,
        &ProtocolJsonValue::Boolean(false)
    );
    assert_eq!(
        field(&document, "strict_scalar_provider_identity")?,
        &ProtocolJsonValue::Null
    );
    assert!(capability_verification::verify(
        &bytes, &artifact, &result, producer, &failed
    ));
    assert!(!capability_verification::verify(
        &bytes, &artifact, &result, producer, &snapshot
    ));
    Ok(())
}
