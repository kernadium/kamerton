//! Exact existing topology evidence joins, separated without semantic changes.

use super::{
    NOT_EXPOSED, SHARED_MEMORY_PREDICATE_ID, TOPOLOGY_FACTS, TrustedProducer, VECTOR_PREDICATE_ID,
    array_field, object_field, reference_matches,
};
use kamerton_contracts::v1::{
    ArtifactReference, CacheLevel, CapabilityDeviceKey, CapabilityFactSlot,
    CapabilityPredicateRegistration, CapabilityRegistry, ProtocolJsonValue,
};

pub(super) fn matches(
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    device: &kamerton_contracts::v1::CapabilityDeviceRow,
    producer: TrustedProducer<'_>,
    registry: &CapabilityRegistry,
) -> bool {
    let topology = device.topology();
    topology_value_slots_match(evidence, artifact, device, producer)
        && not_applicable_matches(
            topology.wave_width(),
            registry.require(VECTOR_PREDICATE_ID).ok(),
        )
        && not_applicable_matches(
            topology.shared_memory_size(),
            registry.require(SHARED_MEMORY_PREDICATE_ID).ok(),
        )
}

fn topology_value_slots_match(
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    device: &kamerton_contracts::v1::CapabilityDeviceRow,
    producer: TrustedProducer<'_>,
) -> bool {
    let topology = device.topology();
    topology_slot_matches(
        topology.compute_unit_count(),
        evidence,
        artifact,
        device.device_key(),
        producer,
        0,
    ) && cache_matches(
        topology.cache_hierarchy().l1(),
        evidence,
        artifact,
        device.device_key(),
        producer,
        1,
    ) && cache_matches(
        topology.cache_hierarchy().l2(),
        evidence,
        artifact,
        device.device_key(),
        producer,
        3,
    ) && cache_matches(
        topology.cache_hierarchy().llc(),
        evidence,
        artifact,
        device.device_key(),
        producer,
        5,
    )
}

fn cache_matches(
    level: &CacheLevel,
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    device: &CapabilityDeviceKey,
    producer: TrustedProducer<'_>,
    first_index: usize,
) -> bool {
    topology_slot_matches(
        level.capacity(),
        evidence,
        artifact,
        device,
        producer,
        first_index,
    ) && topology_slot_matches(
        level.line_size(),
        evidence,
        artifact,
        device,
        producer,
        first_index + 1,
    )
}

fn topology_slot_matches<T>(
    slot: &CapabilityFactSlot<T>,
    evidence: &ProtocolJsonValue,
    artifact: &ArtifactReference,
    device: &CapabilityDeviceKey,
    producer: TrustedProducer<'_>,
    index: usize,
) -> bool {
    let Some(reference) = slot.non_exposure_evidence() else {
        return false;
    };
    let pointer = format!("/topology_queries/{index}/query_result");
    let query_id = format!(
        "rust_educational.runtime_query.topology.{}",
        TOPOLOGY_FACTS[index]
    );
    slot.slot_state() == "not_exposed"
        && slot.reason_code() == Some(NOT_EXPOSED)
        && reference_matches(reference, artifact, producer)
        && reference.provenance_class() == "runtime_query"
        && reference.evidence_json_pointer() == pointer
        && reference.executed_device_identity() == Some(device)
        && reference.query_id() == Some(query_id.as_str())
        && topology_value(evidence, index) == Some(&ProtocolJsonValue::String("not_exposed".into()))
}

fn topology_value(evidence: &ProtocolJsonValue, index: usize) -> Option<&ProtocolJsonValue> {
    let row = array_field(evidence, "topology_queries")?.get(index)?;
    object_field(row, "query_result")
}

fn not_applicable_matches<T>(
    slot: &CapabilityFactSlot<T>,
    registration: Option<&CapabilityPredicateRegistration>,
) -> bool {
    let Some(registration) = registration else {
        return false;
    };
    let Some(predicate) = slot.route_predicate() else {
        return false;
    };
    slot.slot_state() == "not_applicable"
        && slot.reason_code() == Some(registration.unsupported_reason_code())
        && predicate.predicate_id() == registration.predicate_id()
        && !predicate.predicate_value()
}
