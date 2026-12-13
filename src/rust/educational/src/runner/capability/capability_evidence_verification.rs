//! Final retained-byte and resolving-value verification before capability publication.

use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceKey, CapabilityEvidenceReference,
    CapabilityPredicateRegistration, CapabilityPredicateRow, CapabilityRegistry, ProtocolJsonValue,
    canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;

use super::super::json_parser;
use crate::engine::EducationalCapabilitySnapshot;

mod topology;

const SCHEMA: &str = "kamerton.rust_capability_evidence/v1";
const STRICT_KIND: &str = super::capability_strict_scalar::KIND;
const STRICT_PREDICATE_ID: &str = "rust_educational.cpu_scalar.project_owned_scalar.execution_environment_strict_scalar_semantics";
const SHARED_MEMORY_PREDICATE_ID: &str =
    "rust_educational.cpu_scalar.project_owned_scalar.software_managed_shared_memory_route_present";
const VECTOR_PREDICATE_ID: &str =
    "rust_educational.cpu_scalar.project_owned_scalar.vector_instruction_route_present";
const NOT_EXPOSED: &str = "runtime_query_not_exposed";
const DATA_TYPES: [&str; 2] = ["bf16", "fp32"];
const PROVIDER_PREDICATES: [&str; 2] = [SHARED_MEMORY_PREDICATE_ID, VECTOR_PREDICATE_ID];
const TOPOLOGY_FACTS: [&str; 7] = [
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
];

#[derive(Clone, Copy)]
struct TrustedProducer<'a> {
    argv: &'a [Box<str>],
    sha256: &'a str,
}

pub(in crate::runner) fn verify(
    evidence_bytes: &[u8],
    artifact: &ArtifactReference,
    result: &CapabilitiesResult,
    producer_sha256: &str,
    producer_argv: &[Box<str>],
    snapshot: &EducationalCapabilitySnapshot,
) -> bool {
    let Ok(evidence) = json_parser::parse_json(evidence_bytes) else {
        return false;
    };
    let Ok(canonical) = canonicalize_protocol_json(&evidence) else {
        return false;
    };
    let Ok(registry) = super::capability_result::registry() else {
        return false;
    };
    let Ok(strict_registration) = registry.require(STRICT_PREDICATE_ID) else {
        return false;
    };
    let Ok(strict_identity) =
        super::capability_strict_scalar::identity(snapshot, strict_registration)
    else {
        return false;
    };
    let producer = TrustedProducer {
        argv: producer_argv,
        sha256: producer_sha256,
    };
    canonical == evidence_bytes
        && result_identity_matches(result, &evidence)
        && artifact_matches_bytes(artifact, evidence_bytes)
        && super::capability_evidence_shape_verification::matches(&evidence)
        && super::capability_strict_scalar::matches(&evidence, snapshot, strict_registration)
        && object_field(&evidence, "predicate_value")
            == Some(&ProtocolJsonValue::Boolean(
                snapshot.strict_scalar_semantics_supported(),
            ))
        && envelope_matches(&evidence, result.device_rows()[0].device_key(), producer)
        && denominator_identities_match(&evidence)
        && predicates_match(
            &evidence,
            artifact,
            result,
            producer,
            &registry,
            &strict_identity,
        )
        && topology::matches(
            &evidence,
            artifact,
            &result.device_rows()[0],
            producer,
            &registry,
        )
}

fn result_identity_matches(result: &CapabilitiesResult, evidence: &ProtocolJsonValue) -> bool {
    result.device_rows().len() == 1
        && result
            .require_resident_forward_observation(evidence)
            .is_ok()
        && super::training_state_residency::declared()
            .is_ok_and(|expected| &expected == result.training_state_residency())
}

fn artifact_matches_bytes(artifact: &ArtifactReference, evidence_bytes: &[u8]) -> bool {
    artifact.byte_count() == evidence_bytes.len().to_string()
        && artifact.sha256() == sha256_hex(evidence_bytes)
}

fn envelope_matches(
    evidence: &ProtocolJsonValue,
    device: &CapabilityDeviceKey,
    producer: TrustedProducer<'_>,
) -> bool {
    string_field(evidence, "schema") == Some(SCHEMA)
        && string_field(evidence, "producer_identity_sha256") == Some(producer.sha256)
        && string_field(evidence, "predicate_id") == Some(STRICT_PREDICATE_ID)
        && object_field(evidence, "device_key")
            .is_some_and(|value| device_key_matches(value, device))
}

fn device_key_matches(evidence: &ProtocolJsonValue, device: &CapabilityDeviceKey) -> bool {
    let Some(target) = object_field(evidence, "target_identity") else {
        return false;
    };
    string_field(evidence, "engine_id") == Some(device.engine_id())
        && string_field(evidence, "backend_id") == Some(device.backend_id())
        && string_field(evidence, "provider_id") == Some(device.provider_id())
        && string_field(evidence, "device_id") == Some(device.device_id())
        && string_field(target, "scheme") == Some(device.target_identity().scheme())
        && string_field(target, "value") == Some(device.target_identity().value())
}

fn denominator_identities_match(evidence: &ProtocolJsonValue) -> bool {
    row_sequence_matches(evidence, "dtype_predicates", "dtype", &DATA_TYPES)
        && row_sequence_matches(
            evidence,
            "provider_predicates",
            "predicate_id",
            &PROVIDER_PREDICATES,
        )
        && row_sequence_matches(evidence, "topology_queries", "fact_id", &TOPOLOGY_FACTS)
        && array_field(evidence, "topology_queries").is_some_and(|rows| {
            rows.iter()
                .all(|row| string_field(row, "reason_code") == Some(NOT_EXPOSED))
        })
}

fn row_sequence_matches(
    evidence: &ProtocolJsonValue,
    collection_name: &str,
    identity_name: &str,
    expected: &[&str],
) -> bool {
    let Some(rows) = array_field(evidence, collection_name) else {
        return false;
    };
    rows.len() == expected.len()
        && rows
            .iter()
            .zip(expected)
            .all(|(row, identity)| string_field(row, identity_name) == Some(*identity))
}

fn predicates_match(
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    result: &CapabilitiesResult,
    producer: TrustedProducer<'_>,
    registry: &CapabilityRegistry,
    strict_identity: &str,
) -> bool {
    result
        .predicate_rows()
        .iter()
        .all(|row| predicate_matches(evidence, artifact, row, producer, registry, strict_identity))
}

fn predicate_matches(
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    row: &CapabilityPredicateRow,
    producer: TrustedProducer<'_>,
    registry: &CapabilityRegistry,
    strict_identity: &str,
) -> bool {
    let Ok(registration) = registry.require(row.predicate_id()) else {
        return false;
    };
    if registration.dtype().is_some()
        && matches!(
            registration.predicate_kind(),
            "library_accelerated" | "native_matrix_core_on_this_device"
        )
    {
        return unclaimed_dtype_matches(evidence, row, registration);
    }
    let Some(reference) = row.evidence_reference() else {
        return false;
    };
    reference_matches(reference, artifact, producer)
        && reference.provenance_class() == registration.evaluation_classification()
        && expected_pointer(registration).as_deref() == Some(reference.evidence_json_pointer())
        && containing_row_matches(evidence, registration)
        && registered_predicate_value(evidence, registration)
            == Some(&row.predicate_value().to_protocol_json())
        && predicate_provenance_matches(reference, row, registration, Some(strict_identity))
}

fn unclaimed_dtype_matches(
    evidence: &ProtocolJsonValue,
    row: &CapabilityPredicateRow,
    registration: &CapabilityPredicateRegistration,
) -> bool {
    row.predicate_value() == kamerton_contracts::v1::CapabilityAnswer::NotClaimed
        && row.evidence_reference().is_none()
        && row.missing_proof() == Some(super::capability_result::dtype::MISSING_PROOF)
        && registered_predicate_value(evidence, registration)
            == Some(&row.predicate_value().to_protocol_json())
}

fn registered_predicate_value<'a>(
    evidence: &'a ProtocolJsonValue,
    registration: &CapabilityPredicateRegistration,
) -> Option<&'a ProtocolJsonValue> {
    if registration.predicate_kind() == STRICT_KIND {
        return object_field(evidence, "predicate_value");
    }
    if let Some(dtype) = registration.dtype() {
        let row = array_field(evidence, "dtype_predicates")?.get(dtype_index(dtype)?)?;
        return object_field(row, dtype_predicate_name(registration.predicate_kind())?);
    }
    let row = array_field(evidence, "provider_predicates")?
        .get(provider_index(registration.predicate_kind())?)?;
    object_field(row, "predicate_value")
}

fn expected_pointer(registration: &CapabilityPredicateRegistration) -> Option<String> {
    if registration.predicate_kind() == STRICT_KIND {
        return Some("/predicate_value".into());
    }
    if let Some(dtype) = registration.dtype() {
        return Some(format!(
            "/dtype_predicates/{}/{}",
            dtype_index(dtype)?,
            dtype_predicate_name(registration.predicate_kind())?
        ));
    }
    Some(format!(
        "/provider_predicates/{}/predicate_value",
        provider_index(registration.predicate_kind())?
    ))
}

fn containing_row_matches(
    evidence: &ProtocolJsonValue,
    registration: &CapabilityPredicateRegistration,
) -> bool {
    if registration.predicate_kind() == STRICT_KIND {
        return string_field(evidence, "predicate_id") == Some(registration.predicate_id());
    }
    if let Some(dtype) = registration.dtype() {
        let row = array_field(evidence, "dtype_predicates")
            .and_then(|rows| rows.get(dtype_index(dtype)?));
        return row.is_some_and(|value| string_field(value, "dtype") == Some(dtype));
    }
    let row = array_field(evidence, "provider_predicates")
        .and_then(|rows| rows.get(provider_index(registration.predicate_kind())?));
    row.is_some_and(|value| {
        string_field(value, "predicate_id") == Some(registration.predicate_id())
    })
}

pub(in crate::runner) fn predicate_provenance_matches(
    reference: &CapabilityEvidenceReference,
    row: &CapabilityPredicateRow,
    registration: &CapabilityPredicateRegistration,
    strict_identity: Option<&str>,
) -> bool {
    match registration.evaluation_classification() {
        "runtime_query" => {
            runtime_provenance_matches(reference, row, registration, strict_identity)
        }
        "compile_target" => compile_provenance_matches(reference, row),
        _ => false,
    }
}

fn runtime_provenance_matches(
    reference: &CapabilityEvidenceReference,
    row: &CapabilityPredicateRow,
    registration: &CapabilityPredicateRegistration,
    strict_identity: Option<&str>,
) -> bool {
    reference.executed_device_identity() == Some(row.device_key())
        && expected_runtime_query_id(registration, strict_identity)
            .is_some_and(|expected| reference.query_id() == Some(expected.as_str()))
}

fn expected_runtime_query_id(
    registration: &CapabilityPredicateRegistration,
    strict_identity: Option<&str>,
) -> Option<String> {
    if registration.predicate_kind() == STRICT_KIND {
        strict_identity.map(str::to_owned)
    } else {
        Some(format!(
            "rust_educational.runtime_query.{}",
            registration.predicate_id()
        ))
    }
}

fn compile_provenance_matches(
    reference: &CapabilityEvidenceReference,
    row: &CapabilityPredicateRow,
) -> bool {
    let Some(predicate) = reference.capability_predicate() else {
        return false;
    };
    reference.target_identity() == Some(row.device_key().target_identity())
        && predicate.predicate_id() == row.predicate_id()
        && Some(predicate.predicate_value()) == row.predicate_value().proven_value()
}

fn reference_matches(
    reference: &CapabilityEvidenceReference,
    artifact: &ArtifactReference,
    producer: TrustedProducer<'_>,
) -> bool {
    reference.evidence_path() == artifact.path()
        && reference.evidence_media_type() == artifact.media_type()
        && reference.evidence_byte_count() == artifact.byte_count()
        && reference.evidence_sha256() == artifact.sha256()
        && reference.producer_exit_code() == 0
        && reference.producer_identity_sha256() == producer.sha256
        && reference.producer_argv() == producer.argv
}

fn dtype_index(value: &str) -> Option<usize> {
    DATA_TYPES.iter().position(|candidate| *candidate == value)
}

fn dtype_predicate_name(value: &str) -> Option<&str> {
    matches!(
        value,
        "type_present" | "library_accelerated" | "native_matrix_core_on_this_device"
    )
    .then_some(value)
}

fn provider_index(value: &str) -> Option<usize> {
    match value {
        "software_managed_shared_memory_route_present" => Some(0),
        "vector_instruction_route_present" => Some(1),
        _ => None,
    }
}

fn string_field<'a>(value: &'a ProtocolJsonValue, name: &str) -> Option<&'a str> {
    match object_field(value, name)? {
        ProtocolJsonValue::String(value) => Some(value),
        _ => None,
    }
}

pub(in crate::runner) fn array_field<'a>(
    value: &'a ProtocolJsonValue,
    name: &str,
) -> Option<&'a [ProtocolJsonValue]> {
    match object_field(value, name)? {
        ProtocolJsonValue::Array(values) => Some(values),
        _ => None,
    }
}

pub(in crate::runner) fn object_field<'a>(
    value: &'a ProtocolJsonValue,
    name: &str,
) -> Option<&'a ProtocolJsonValue> {
    value
        .object_members()?
        .iter()
        .find_map(|(candidate, value)| (candidate.as_ref() == name).then_some(value))
}
