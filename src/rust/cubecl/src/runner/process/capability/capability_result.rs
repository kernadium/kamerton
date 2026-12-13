//! The typed PROTOCOL-001 capability result for one executed rust_cubecl capability query.

use kamerton_contracts::v1::{
    ArtifactReference, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityContractError,
    CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityEvidenceValues, CapabilityFactSlot, CapabilityPredicateReference,
    CapabilityPredicateRegistration, CapabilityPredicateRow, CapabilityRegistry,
    CapabilityTopology, DtypeCapabilityRow, ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonError,
};

use crate::engine::CubeClCapabilitySnapshot;

use super::capability_evidence::{NOT_EXPOSED, TOPOLOGY_FACTS, provider_predicate_value};
use super::capability_registry::{
    DATA_TYPES, ENGINE_ID, PROVIDER_KINDS, STRICT_SCALAR, VECTOR, predicate_id, provider_route,
    unsupported_reason,
};

/// A capability product could not authenticate its captured observations or wire values.
#[derive(Debug)]
pub(super) struct CapabilityProductError;

impl core::fmt::Display for CapabilityProductError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("capability product authentication or representation failed")
    }
}

impl std::error::Error for CapabilityProductError {}

impl From<CapabilityContractError> for CapabilityProductError {
    fn from(_: CapabilityContractError) -> Self {
        Self
    }
}

impl From<ProtocolJsonError> for CapabilityProductError {
    fn from(_: ProtocolJsonError) -> Self {
        Self
    }
}

/// The producer that executed the query and wrote the evidence artifact.
#[derive(Clone, Copy)]
pub(super) struct CapabilityProducer<'a> {
    pub(super) argv: &'a [Box<str>],
    pub(super) sha256: &'a str,
}

pub(super) fn compose(
    snapshot: &CubeClCapabilitySnapshot,
    device: CapabilityDeviceKey,
    artifact: &ArtifactReference,
    producer: CapabilityProducer<'_>,
    registry: &CapabilityRegistry,
    roster_sha256: &str,
) -> Result<CapabilitiesResult, CapabilityProductError> {
    let evidence = EvidenceSource {
        device: &device,
        artifact,
        producer,
    };
    let topology = topology(snapshot, &evidence, registry)?;
    let dtype_rows = snapshot
        .data_type_capabilities()
        .iter()
        .map(|row| {
            DtypeCapabilityRow::new(
                row.data_type().identifier(),
                dtype_answer(snapshot, row.data_type().identifier(), "type_present"),
                kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
                kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let provider = provider_route(snapshot.route());
    let mut predicates = Vec::new();
    for registration in registry
        .registrations()
        .iter()
        .filter(|registration| registration.provider_route_id() == provider)
    {
        let value = predicate_value(snapshot, registration);
        let Some(value) = value.proven_value() else {
            predicates.push(CapabilityPredicateRow::not_claimed(
                device.clone(),
                registration.predicate_id(),
                MISSING_PROOF,
                registry,
            )?);
            continue;
        };
        let reference = predicate_evidence(&evidence, registration, snapshot, value, registry)?;
        predicates.push(CapabilityPredicateRow::new(
            device.clone(),
            registration.predicate_id(),
            value,
            reference,
            registry,
        )?);
    }
    let device_row = CapabilityDeviceRow::new(device, topology, dtype_rows, Vec::new());
    CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        roster_sha256,
        vec![device_row],
        predicates,
        super::training_state_residency::declared()?,
        registry,
    )
    .map_err(Into::into)
}

/// The artifact and producer every evidence reference of one result authenticates.
struct EvidenceSource<'a> {
    device: &'a CapabilityDeviceKey,
    artifact: &'a ArtifactReference,
    producer: CapabilityProducer<'a>,
}

impl EvidenceSource<'_> {
    fn values(&self, pointer: String) -> CapabilityEvidenceValues {
        CapabilityEvidenceValues {
            evidence_path: self.artifact.path().into(),
            evidence_media_type: self.artifact.media_type().into(),
            evidence_byte_count: self.artifact.byte_count().into(),
            evidence_sha256: self.artifact.sha256().into(),
            evidence_json_pointer: pointer.into_boxed_str(),
            producer_argv: self.producer.argv.into(),
            producer_identity_sha256: self.producer.sha256.into(),
        }
    }
}

pub(super) const MISSING_PROOF: &str = "The selected CubeCL route lacks a bound emitted-code scan or executed-counter proof of library acceleration or native matrix-unit use/non-use; storage presence requires its own executed witness.";

pub(super) fn dtype_answer(
    snapshot: &CubeClCapabilitySnapshot,
    dtype: &str,
    kind: &str,
) -> kamerton_contracts::v1::CapabilityAnswer {
    use kamerton_contracts::v1::CapabilityAnswer::NotClaimed;
    if kind != "type_present" {
        return NotClaimed;
    }
    dtype_index(dtype)
        .and_then(|index| {
            snapshot
                .storage_witnesses()
                .map(|rows| rows[index].answer())
        })
        .unwrap_or(NotClaimed)
}

fn predicate_value(
    snapshot: &CubeClCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> kamerton_contracts::v1::CapabilityAnswer {
    let kind = registration.predicate_kind();
    match registration.dtype().and_then(dtype_index) {
        Some(index) => dtype_answer(snapshot, DATA_TYPES[index], kind),
        None if kind == STRICT_SCALAR => snapshot.strict_scalar_semantics_supported().into(),
        None => provider_predicate_value(snapshot, kind).into(),
    }
}

fn predicate_evidence(
    evidence: &EvidenceSource<'_>,
    registration: &CapabilityPredicateRegistration,
    snapshot: &CubeClCapabilitySnapshot,
    value: bool,
    registry: &CapabilityRegistry,
) -> Result<CapabilityEvidenceReference, CapabilityProductError> {
    let values = evidence.values(evidence_pointer(registration));
    if registration.evaluation_classification() == "compile_target" {
        return CapabilityEvidenceReference::compile_target(
            values,
            evidence.device.target_identity().clone(),
            CapabilityPredicateReference::new(registration.predicate_id(), value, registry)?,
        )
        .map_err(Into::into);
    }
    let query_id = if registration.predicate_kind() == STRICT_SCALAR {
        super::capability_strict_scalar::identity(snapshot, registration)?
    } else {
        format!("{ENGINE_ID}.runtime_query.{}", registration.predicate_id())
    };
    CapabilityEvidenceReference::runtime_query(values, query_id, evidence.device.clone())
        .map_err(Into::into)
}

/// Returns the JSON pointer that resolves one predicate's value inside the evidence artifact.
pub(super) fn evidence_pointer(registration: &CapabilityPredicateRegistration) -> String {
    let kind = registration.predicate_kind();
    if let Some(index) = registration.dtype().and_then(dtype_index) {
        return format!("/dtype_predicates/{index}/{kind}");
    }
    match PROVIDER_KINDS.iter().position(|provider| *provider == kind) {
        Some(index) => format!("/provider_predicates/{index}/predicate_value"),
        None => "/predicate_value".to_owned(),
    }
}

fn dtype_index(dtype: &str) -> Option<usize> {
    DATA_TYPES.iter().position(|candidate| *candidate == dtype)
}

fn topology(
    snapshot: &CubeClCapabilitySnapshot,
    evidence: &EvidenceSource<'_>,
    registry: &CapabilityRegistry,
) -> Result<CapabilityTopology, CapabilityContractError> {
    let route = snapshot.route();
    let absent = |kind: &str| {
        CapabilityPredicateReference::new(predicate_id(route, None, kind), false, registry)
    };
    let level = |capacity: usize| -> Result<CacheLevel, CapabilityContractError> {
        CacheLevel::new(
            not_exposed(evidence, capacity)?,
            not_exposed(evidence, capacity + 1)?,
        )
    };
    let shared_memory = CapabilityFactSlot::reported(
        snapshot
            .topology()
            .max_shared_memory_byte_count()
            .to_string()
            .into_boxed_str(),
        CapabilityEvidenceReference::runtime_query(
            evidence.values("/topology_queries/7/value".into()),
            format!("{ENGINE_ID}.runtime_query.topology.{}", TOPOLOGY_FACTS[7]),
            evidence.device.clone(),
        )?,
    );
    CapabilityTopology::new(
        compute_units(snapshot, evidence)?,
        CapabilityFactSlot::not_applicable(unsupported_reason(VECTOR), absent(VECTOR)?, registry)?,
        CacheHierarchy::new(level(1)?, level(3)?, level(5)?),
        shared_memory,
    )
}

fn compute_units(
    snapshot: &CubeClCapabilitySnapshot,
    evidence: &EvidenceSource<'_>,
) -> Result<CapabilityFactSlot<Box<str>>, CapabilityContractError> {
    let Some(value) = snapshot.topology().compute_unit_count() else {
        return not_exposed(evidence, 0);
    };
    Ok(CapabilityFactSlot::reported(
        value.to_string().into_boxed_str(),
        CapabilityEvidenceReference::runtime_query(
            evidence.values("/topology_queries/0/value".into()),
            format!("{ENGINE_ID}.runtime_query.topology.{}", TOPOLOGY_FACTS[0]),
            evidence.device.clone(),
        )?,
    ))
}

fn not_exposed<T>(
    evidence: &EvidenceSource<'_>,
    index: usize,
) -> Result<CapabilityFactSlot<T>, CapabilityContractError> {
    CapabilityFactSlot::not_exposed_topology(
        NOT_EXPOSED,
        evidence.values(format!("/topology_queries/{index}/query_result")),
        ENGINE_ID,
        TOPOLOGY_FACTS[index],
        evidence.device.clone(),
    )
}
