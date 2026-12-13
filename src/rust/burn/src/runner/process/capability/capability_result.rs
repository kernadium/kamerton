//! Closed typed result joins the Burn query's exact evidence and declared fixture roster.

use crate::engine::capability_observation::{BurnExecutedCapabilityObservation, dtype_values};
use kamerton_contracts::v1::{
    ArtifactReference, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityContractError,
    CapabilityDeviceKey, CapabilityDeviceRow, CapabilityEvidenceReference,
    CapabilityEvidenceValues, CapabilityFactSlot, CapabilityPredicateReference,
    CapabilityPredicateRow, CapabilityRegistry, CapabilityTopology, DtypeCapabilityRow,
    ENGINE_PROTOCOL_CONTRACT_ID,
};

pub(super) struct Producer<'a> {
    pub(super) argv: &'a [Box<str>],
    pub(super) sha256: &'a str,
}

pub(super) fn compose(
    observation: &BurnExecutedCapabilityObservation,
    device: CapabilityDeviceKey,
    artifact: &ArtifactReference,
    producer: Producer<'_>,
    registry: &CapabilityRegistry,
    roster: &str,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let source = Evidence {
        device: &device,
        artifact,
        producer,
    };
    let mut predicates = Vec::new();
    for (index, row) in registry.registrations().iter().enumerate() {
        let value = super::capability_registry::value(observation, row);
        let Some(value) = value.proven_value() else {
            predicates.push(CapabilityPredicateRow::not_claimed(
                device.clone(),
                row.predicate_id(),
                super::capability_registry::missing_proof(row),
                registry,
            )?);
            continue;
        };
        let values = source.values(format!("/predicates/{index}/predicate_value"));
        let evidence = if row.evaluation_classification() == "compile_target" {
            CapabilityEvidenceReference::compile_target(
                values,
                device.target_identity().clone(),
                CapabilityPredicateReference::new(row.predicate_id(), value, registry)?,
            )?
        } else {
            source.query(values, row.predicate_id())?
        };
        predicates.push(CapabilityPredicateRow::new(
            device.clone(),
            row.predicate_id(),
            value,
            evidence,
            registry,
        )?);
    }
    let types = super::capability_registry::DTYPES
        .into_iter()
        .zip(dtype_values(observation))
        .map(|(dtype, values)| DtypeCapabilityRow::new(dtype, values[0], values[1], values[2]))
        .collect::<Result<Vec<_>, _>>()?;
    let topology = topology(observation, &source)?;
    let row = CapabilityDeviceRow::new(device, topology, types, Vec::new());
    let result = CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        roster,
        vec![row],
        predicates,
        super::training_state_residency::declared()?,
        registry,
    )?;
    match &observation.resident_forward_sequence {
        Some(observed) => result.with_resident_forward_sequence(observed.clone()),
        None => Ok(result),
    }
}

struct Evidence<'a> {
    device: &'a CapabilityDeviceKey,
    artifact: &'a ArtifactReference,
    producer: Producer<'a>,
}

impl Evidence<'_> {
    fn values(&self, pointer: String) -> CapabilityEvidenceValues {
        CapabilityEvidenceValues::from_artifact(
            self.artifact,
            self.producer.argv,
            self.producer.sha256,
            pointer,
        )
    }

    fn query(
        &self,
        values: CapabilityEvidenceValues,
        query: &str,
    ) -> Result<CapabilityEvidenceReference, CapabilityContractError> {
        CapabilityEvidenceReference::runtime_query(
            values,
            format!("rust_burn.runtime_query.{query}"),
            self.device.clone(),
        )
    }

    fn fact<T>(
        &self,
        index: usize,
        value: Option<T>,
    ) -> Result<CapabilityFactSlot<T>, CapabilityContractError> {
        let member = if value.is_some() {
            "value"
        } else {
            "query_result"
        };
        let evidence = self.query(
            self.values(format!("/topology_queries/{index}/{member}")),
            super::capability_evidence::FACTS[index],
        )?;
        match value {
            Some(value) => Ok(CapabilityFactSlot::reported(value, evidence)),
            None => {
                CapabilityFactSlot::not_exposed(super::capability_evidence::NOT_EXPOSED, evidence)
            }
        }
    }
}

fn topology(
    observation: &BurnExecutedCapabilityObservation,
    source: &Evidence<'_>,
) -> Result<CapabilityTopology, CapabilityContractError> {
    let values = super::capability_evidence::fact_values(observation);
    let fixed = |index| {
        source.fact(
            index,
            values[index].map(|value| value.to_string().into_boxed_str()),
        )
    };
    let cache = |index| CacheLevel::new(source.fact(index, None)?, source.fact(index + 1, None)?);
    CapabilityTopology::new(
        fixed(0)?,
        fixed(1)?,
        CacheHierarchy::new(cache(3)?, cache(5)?, cache(7)?),
        fixed(2)?,
    )
}
