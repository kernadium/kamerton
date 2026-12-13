//! Final re-verification of the retained evidence bytes before a capability result publishes.
//!
//! Every evidence reference must authenticate the exact artifact and producer, and its pointer
//! must resolve inside those bytes to the exact value the result reports.

use crate::engine::CubeClCapabilitySnapshot;
use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityFactSlot, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;

use super::capability_result::CapabilityProducer;
use super::json_parser;

/// The artifact and producer every evidence reference must name exactly.
#[derive(Clone, Copy)]
struct Binding<'a> {
    artifact: &'a ArtifactReference,
    producer: CapabilityProducer<'a>,
}

impl Binding<'_> {
    fn authenticates(self, reference: &CapabilityEvidenceReference) -> bool {
        reference.evidence_path() == self.artifact.path()
            && reference.evidence_media_type() == self.artifact.media_type()
            && reference.evidence_byte_count() == self.artifact.byte_count()
            && reference.evidence_sha256() == self.artifact.sha256()
            && reference.producer_argv() == self.producer.argv
            && reference.producer_exit_code() == 0
            && reference.producer_identity_sha256() == self.producer.sha256
    }
}

pub(super) fn verify(
    evidence_bytes: &[u8],
    artifact: &ArtifactReference,
    result: &CapabilitiesResult,
    producer: CapabilityProducer<'_>,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    let Ok(evidence) = json_parser::parse_json(evidence_bytes) else {
        return false;
    };
    let binding = Binding { artifact, producer };
    canonicalize_protocol_json(&evidence).is_ok_and(|canonical| canonical == evidence_bytes)
        && result
            .require_resident_forward_observation(&evidence)
            .is_ok()
        && super::training_state_residency::declared()
            .is_ok_and(|expected| &expected == result.training_state_residency())
        && artifact.byte_count() == evidence_bytes.len().to_string()
        && artifact.sha256() == sha256_hex(evidence_bytes)
        && envelope_resolves(&evidence, result, producer)
        && strict_scalar_resolves(&evidence, result, snapshot)
        && super::declared_selftest::digest()
            .is_ok_and(|digest| digest == result.selftest_fixture_roster_sha256())
        && predicates_resolve(&evidence, result, binding, snapshot)
        && result
            .device_rows()
            .iter()
            .all(|device| topology_resolves(&evidence, device, binding, snapshot))
}

fn envelope_resolves(
    evidence: &ProtocolJsonValue,
    result: &CapabilitiesResult,
    producer: CapabilityProducer<'_>,
) -> bool {
    let [device] = result.device_rows() else {
        return false;
    };
    let expected = kamerton_contracts::v1::project_capability_device_key(device.device_key());
    resolve(evidence, "/device_key").is_some_and(|actual| {
        match (
            canonicalize_protocol_json(actual),
            canonicalize_protocol_json(&expected),
        ) {
            (Ok(actual), Ok(expected)) => actual == expected,
            _ => false,
        }
    }) && resolve(evidence, "/producer_identity_sha256")
        == Some(&ProtocolJsonValue::String(producer.sha256.into()))
}

/// The evidence document's top-level members, apart from the resident observation.
const EVIDENCE_MEMBERS: [&str; 16] = [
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
    "runtime_observation",
    "schema",
    "storage_witnesses",
    "strict_scalar_provider_identity",
    "topology_queries",
    "witness_results",
];

/// Requires exactly the evidence members. The executed resident observation is one more member
/// exactly when the result advertises it; `require_resident_forward_observation` binds its value.
fn members_exact(evidence: &ProtocolJsonValue, result: &CapabilitiesResult) -> bool {
    let Some(members) = evidence.object_members() else {
        return false;
    };
    let resident = result
        .resident_forward_sequence()
        .map(|_| "resident_forward_sequence");
    members.len() == EVIDENCE_MEMBERS.len() + usize::from(resident.is_some())
        && EVIDENCE_MEMBERS
            .into_iter()
            .chain(resident)
            .all(|name| members.iter().any(|(actual, _)| actual.as_ref() == name))
}

fn strict_scalar_resolves(
    evidence: &ProtocolJsonValue,
    result: &CapabilitiesResult,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    if !members_exact(evidence, result) {
        return false;
    }
    let Ok(registry) = super::capability_registry::registry() else {
        return false;
    };
    let id = super::capability_registry::predicate_id(
        snapshot.route(),
        None,
        super::capability_registry::STRICT_SCALAR,
    );
    let Ok(registration) = registry.require(&id) else {
        return false;
    };
    let Some(row) = result
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == id)
    else {
        return false;
    };
    let Ok(identity) = super::capability_strict_scalar::identity(snapshot, registration) else {
        return false;
    };
    resolve(evidence, "/schema")
        == Some(&ProtocolJsonValue::String(
            super::capability_evidence::SCHEMA.into(),
        ))
        && resolve(evidence, "/predicate_id") == Some(&ProtocolJsonValue::String(id.into()))
        && row.predicate_value().proven_value()
            == Some(snapshot.strict_scalar_semantics_supported())
        && row
            .evidence_reference()
            .and_then(|reference| reference.query_id())
            == Some(identity.as_str())
        && resolve(evidence, "/strict_scalar_provider_identity")
            == Some(
                &snapshot
                    .strict_scalar_provider_identity()
                    .map_or(ProtocolJsonValue::Null, |value| {
                        ProtocolJsonValue::String(value.into())
                    }),
            )
        && super::capability_strict_scalar::matches(evidence, snapshot, registration)
}

fn predicates_resolve(
    evidence: &ProtocolJsonValue,
    result: &CapabilitiesResult,
    binding: Binding<'_>,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    let Ok(registry) = super::capability_registry::registry() else {
        return false;
    };
    result.predicate_rows().iter().all(|row| {
        let Ok(registration) = registry.require(row.predicate_id()) else {
            return false;
        };
        if registration.dtype().is_some_and(|dtype| {
            super::capability_result::dtype_answer(snapshot, dtype, registration.predicate_kind())
                != row.predicate_value()
        }) {
            return false;
        }
        let Some(reference) = row.evidence_reference() else {
            let Some(dtype) = registration.dtype() else {
                return false;
            };
            return row.predicate_value() == kamerton_contracts::v1::CapabilityAnswer::NotClaimed
                && row.missing_proof() == Some(super::capability_result::MISSING_PROOF)
                && super::capability_result::dtype_answer(
                    snapshot,
                    dtype,
                    registration.predicate_kind(),
                ) == row.predicate_value()
                && resolve(
                    evidence,
                    &super::capability_result::evidence_pointer(registration),
                ) == Some(&row.predicate_value().to_protocol_json());
        };
        binding.authenticates(reference)
            && resolve(evidence, reference.evidence_json_pointer())
                == Some(&row.predicate_value().to_protocol_json())
    })
}

/// Reported units must preserve the query's actual observation; absent facts retain non-exposure.
fn topology_resolves(
    evidence: &ProtocolJsonValue,
    device: &CapabilityDeviceRow,
    binding: Binding<'_>,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    let topology = device.topology();
    let hierarchy = topology.cache_hierarchy();
    let not_exposed = ProtocolJsonValue::String("not_exposed".into());
    compute_units_resolve(evidence, topology.compute_unit_count(), binding, snapshot)
        && shared_memory_resolves(evidence, topology.shared_memory_size(), binding, snapshot)
        && [
            non_exposure(hierarchy.l1().capacity()),
            non_exposure(hierarchy.l1().line_size()),
            non_exposure(hierarchy.l2().capacity()),
            non_exposure(hierarchy.l2().line_size()),
            non_exposure(hierarchy.llc().capacity()),
            non_exposure(hierarchy.llc().line_size()),
        ]
        .into_iter()
        .all(|reference| {
            reference.is_some_and(|reference| {
                binding.authenticates(reference)
                    && resolve(evidence, reference.evidence_json_pointer()) == Some(&not_exposed)
            })
        })
}

fn shared_memory_resolves(
    evidence: &ProtocolJsonValue,
    slot: &CapabilityFactSlot<Box<str>>,
    binding: Binding<'_>,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    let expected = snapshot
        .topology()
        .max_shared_memory_byte_count()
        .to_string();
    slot.value().map(Box::as_ref) == Some(expected.as_str())
        && slot.provenance().is_some_and(|reference| {
            binding.authenticates(reference)
                && reference.evidence_json_pointer() == "/topology_queries/7/value"
                && resolve(evidence, reference.evidence_json_pointer())
                    == Some(&ProtocolJsonValue::String(expected.into()))
        })
}

fn compute_units_resolve(
    evidence: &ProtocolJsonValue,
    slot: &CapabilityFactSlot<Box<str>>,
    binding: Binding<'_>,
    snapshot: &CubeClCapabilitySnapshot,
) -> bool {
    let (reference, expected) = match snapshot.topology().compute_unit_count() {
        Some(value) if value > 0 => {
            if slot.value().map(Box::as_ref) != Some(value.to_string().as_str()) {
                return false;
            }
            (
                slot.provenance(),
                ProtocolJsonValue::String(value.to_string().into()),
            )
        }
        Some(_) => return false,
        None => (
            slot.non_exposure_evidence(),
            ProtocolJsonValue::String("not_exposed".into()),
        ),
    };
    reference.is_some_and(|reference| {
        binding.authenticates(reference)
            && resolve(evidence, reference.evidence_json_pointer()) == Some(&expected)
    })
}

fn non_exposure<T>(slot: &CapabilityFactSlot<T>) -> Option<&CapabilityEvidenceReference> {
    slot.non_exposure_evidence()
}

/// Resolves one RFC 6901 pointer whose tokens carry no escapes, as every rust_cubecl pointer is built.
pub(super) fn resolve<'a>(
    value: &'a ProtocolJsonValue,
    pointer: &str,
) -> Option<&'a ProtocolJsonValue> {
    let tokens = pointer.strip_prefix('/')?;
    tokens.split('/').try_fold(value, |current, token| {
        if token.contains('~') {
            return None;
        }
        match current {
            ProtocolJsonValue::Object(members) => members
                .iter()
                .find(|(name, _)| name.as_ref() == token)
                .map(|(_, member)| member),
            ProtocolJsonValue::Array(items) => items.get(token.parse::<usize>().ok()?),
            _ => None,
        }
    })
}
