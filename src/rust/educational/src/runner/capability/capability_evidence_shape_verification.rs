//! Closed-shape and strict-provider checks for retained Rust capability evidence.

use kamerton_contracts::v1::ProtocolJsonValue;

use super::capability_evidence_verification::{array_field, object_field};
use crate::random_number_generation::StrictNormalMath;

const TOP_LEVEL_FIELDS: [&str; 14] = [
    "assessment_identity",
    "battery_revision",
    "device_key",
    "dtype_predicates",
    "executed_runtime_identity",
    "fixture_identity",
    "predicate_id",
    "predicate_value",
    "producer_identity_sha256",
    "provider_predicates",
    "schema",
    "strict_scalar_provider_identity",
    "topology_queries",
    "witness_results",
];
const DEVICE_FIELDS: [&str; 5] = [
    "backend_id",
    "device_id",
    "engine_id",
    "provider_id",
    "target_identity",
];
const TARGET_FIELDS: [&str; 2] = ["scheme", "value"];
const DTYPE_FIELDS: [&str; 4] = [
    "dtype",
    "library_accelerated",
    "native_matrix_core_on_this_device",
    "type_present",
];
const PROVIDER_FIELDS: [&str; 2] = ["predicate_id", "predicate_value"];
const TOPOLOGY_FIELDS: [&str; 3] = ["fact_id", "query_result", "reason_code"];

pub(in crate::runner) fn matches(evidence: &ProtocolJsonValue) -> bool {
    // The executed resident-prediction observation is the one optional top-level member.
    let mut fields = TOP_LEVEL_FIELDS.to_vec();
    if object_field(evidence, "resident_forward_sequence").is_some() {
        fields.push("resident_forward_sequence");
    }
    exact_object(evidence, &fields)
        && device_shape_matches(evidence)
        && rows_match(evidence, "dtype_predicates", &DTYPE_FIELDS)
        && rows_match(evidence, "provider_predicates", &PROVIDER_FIELDS)
        && rows_match(evidence, "topology_queries", &TOPOLOGY_FIELDS)
        && strict_provider_matches(evidence)
}

fn device_shape_matches(evidence: &ProtocolJsonValue) -> bool {
    let Some(device) = object_field(evidence, "device_key") else {
        return false;
    };
    exact_object(device, &DEVICE_FIELDS)
        && object_field(device, "target_identity")
            .is_some_and(|target| exact_object(target, &TARGET_FIELDS))
}

fn rows_match(evidence: &ProtocolJsonValue, name: &str, fields: &[&str]) -> bool {
    array_field(evidence, name).is_some_and(|rows| rows.iter().all(|row| exact_object(row, fields)))
}

fn strict_provider_matches(evidence: &ProtocolJsonValue) -> bool {
    match (
        object_field(evidence, "predicate_value"),
        object_field(evidence, "strict_scalar_provider_identity"),
    ) {
        (Some(ProtocolJsonValue::Boolean(true)), Some(ProtocolJsonValue::String(identity))) => {
            identity.as_ref() == StrictNormalMath::IDENTITY
        }
        (Some(ProtocolJsonValue::Boolean(false)), Some(ProtocolJsonValue::Null)) => true,
        _ => false,
    }
}

fn exact_object(value: &ProtocolJsonValue, expected: &[&str]) -> bool {
    let Some(members) = value.object_members() else {
        return false;
    };
    members.len() == expected.len()
        && expected.iter().all(|name| {
            members
                .iter()
                .any(|(candidate, _)| candidate.as_ref() == *name)
        })
}
