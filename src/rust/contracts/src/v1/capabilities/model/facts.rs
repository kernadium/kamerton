//! Capability fact-slot, cache, and topology structures.

use super::evidence::CapabilityEvidenceReference;
use super::identity::CapabilityPredicateReference;
use crate::v1::capabilities::registry::CapabilityRegistry;
use crate::v1::capabilities::scalar_validation::{
    CapabilityContractError, require_identity, require_positive_u64,
};
use crate::v1::capabilities::validation::registration_reason_matches;

/// Closed reported, not-exposed, or not-applicable capability fact union.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CapabilityFactSlot<T> {
    /// A value and evidence resolving that value.
    Reported {
        /// Exact reported value.
        value: T,
        /// Evidence resolving the value.
        provenance: CapabilityEvidenceReference,
    },
    /// An attempted query proved that the value is not exposed.
    NotExposed {
        /// Stable non-exposure reason.
        reason_code: Box<str>,
        /// Evidence resolving the non-exposure result.
        non_exposure_evidence: CapabilityEvidenceReference,
    },
    /// A registered false route predicate excludes this fact.
    NotApplicable {
        /// Registration-owned false reason.
        reason_code: Box<str>,
        /// Exact false predicate reference.
        route_predicate: CapabilityPredicateReference,
    },
}

impl<T> CapabilityFactSlot<T> {
    /// Creates one reported fact and its resolving evidence.
    #[must_use]
    pub const fn reported(value: T, provenance: CapabilityEvidenceReference) -> Self {
        Self::Reported { value, provenance }
    }

    /// Creates one evidenced non-exposure result.
    pub fn not_exposed(
        reason_code: impl Into<Box<str>>,
        non_exposure_evidence: CapabilityEvidenceReference,
    ) -> Result<Self, CapabilityContractError> {
        let reason_code = reason_code.into();
        require_identity(&reason_code)?;
        Ok(Self::NotExposed {
            reason_code,
            non_exposure_evidence,
        })
    }

    /// Creates one runtime-query non-exposure result for a topology fact.
    pub fn not_exposed_topology(
        reason_code: impl Into<Box<str>>,
        evidence_values: super::evidence::CapabilityEvidenceValues,
        engine_id: &str,
        fact_name: &str,
        device: super::identity::CapabilityDeviceKey,
    ) -> Result<Self, CapabilityContractError> {
        Self::not_exposed(
            reason_code,
            CapabilityEvidenceReference::runtime_query(
                evidence_values,
                format!("{engine_id}.runtime_query.topology.{fact_name}"),
                device,
            )?,
        )
    }

    /// Creates one registration-authenticated not-applicable result.
    pub fn not_applicable(
        reason_code: impl Into<Box<str>>,
        route_predicate: CapabilityPredicateReference,
        registry: &CapabilityRegistry,
    ) -> Result<Self, CapabilityContractError> {
        let reason_code = reason_code.into();
        if route_predicate.predicate_value() {
            return Err(CapabilityContractError::new(
                "not_applicable_predicate_true",
                "not-applicable predicate must evaluate false",
            ));
        }
        let registration = registry.require(route_predicate.predicate_id())?;
        registration_reason_matches(registration, &reason_code)?;
        Ok(Self::NotApplicable {
            reason_code,
            route_predicate,
        })
    }

    /// Returns the closed wire state.
    #[must_use]
    pub const fn slot_state(&self) -> &'static str {
        match self {
            Self::Reported { .. } => "reported",
            Self::NotExposed { .. } => "not_exposed",
            Self::NotApplicable { .. } => "not_applicable",
        }
    }

    /// Returns the reported value when present.
    #[must_use]
    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Reported { value, .. } => Some(value),
            _ => None,
        }
    }

    /// Returns reported-value evidence when present.
    #[must_use]
    pub const fn provenance(&self) -> Option<&CapabilityEvidenceReference> {
        match self {
            Self::Reported { provenance, .. } => Some(provenance),
            _ => None,
        }
    }

    /// Returns the non-value reason when present.
    #[must_use]
    pub fn reason_code(&self) -> Option<&str> {
        match self {
            Self::NotExposed { reason_code, .. } | Self::NotApplicable { reason_code, .. } => {
                Some(reason_code)
            }
            Self::Reported { .. } => None,
        }
    }

    /// Returns the not-applicable predicate when present.
    #[must_use]
    pub const fn route_predicate(&self) -> Option<&CapabilityPredicateReference> {
        match self {
            Self::NotApplicable {
                route_predicate, ..
            } => Some(route_predicate),
            _ => None,
        }
    }

    /// Returns non-exposure evidence when present.
    #[must_use]
    pub const fn non_exposure_evidence(&self) -> Option<&CapabilityEvidenceReference> {
        match self {
            Self::NotExposed {
                non_exposure_evidence,
                ..
            } => Some(non_exposure_evidence),
            _ => None,
        }
    }
}

/// One canonical cache capacity value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheCapacity {
    bytes_per_instance: Box<str>,
    instance_count: Box<str>,
    sharing_scope_id: Box<str>,
}

impl CacheCapacity {
    /// Owns one positive capacity, instance count, and stable sharing scope.
    pub fn new(
        bytes_per_instance: impl Into<Box<str>>,
        instance_count: impl Into<Box<str>>,
        sharing_scope_id: impl Into<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        let bytes_per_instance = bytes_per_instance.into();
        let instance_count = instance_count.into();
        let sharing_scope_id = sharing_scope_id.into();
        require_positive_u64(&bytes_per_instance)?;
        require_positive_u64(&instance_count)?;
        require_identity(&sharing_scope_id)?;
        Ok(Self {
            bytes_per_instance,
            instance_count,
            sharing_scope_id,
        })
    }

    /// Returns bytes per cache instance.
    #[must_use]
    pub fn bytes_per_instance(&self) -> &str {
        &self.bytes_per_instance
    }

    /// Returns the cache instance count.
    #[must_use]
    pub fn instance_count(&self) -> &str {
        &self.instance_count
    }

    /// Returns the stable sharing-scope identity.
    #[must_use]
    pub fn sharing_scope_id(&self) -> &str {
        &self.sharing_scope_id
    }
}

/// Independent capacity and line-size facts for one cache level.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheLevel {
    capacity: CapabilityFactSlot<CacheCapacity>,
    line_size: CapabilityFactSlot<Box<str>>,
}

impl CacheLevel {
    /// Creates one complete cache-level record.
    pub fn new(
        capacity: CapabilityFactSlot<CacheCapacity>,
        line_size: CapabilityFactSlot<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        validate_reported_positive_u64(&line_size)?;
        Ok(Self {
            capacity,
            line_size,
        })
    }

    /// Returns the cache capacity fact.
    #[must_use]
    pub const fn capacity(&self) -> &CapabilityFactSlot<CacheCapacity> {
        &self.capacity
    }

    /// Returns the cache line-size fact.
    #[must_use]
    pub const fn line_size(&self) -> &CapabilityFactSlot<Box<str>> {
        &self.line_size
    }
}

/// Closed L1, L2, and last-level cache hierarchy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheHierarchy {
    l1: CacheLevel,
    l2: CacheLevel,
    llc: CacheLevel,
}

impl CacheHierarchy {
    /// Owns the exact three-level cache denominator.
    #[must_use]
    pub const fn new(l1: CacheLevel, l2: CacheLevel, llc: CacheLevel) -> Self {
        Self { l1, l2, llc }
    }

    /// Returns L1 facts.
    #[must_use]
    pub const fn l1(&self) -> &CacheLevel {
        &self.l1
    }

    /// Returns L2 facts.
    #[must_use]
    pub const fn l2(&self) -> &CacheLevel {
        &self.l2
    }

    /// Returns last-level cache facts.
    #[must_use]
    pub const fn llc(&self) -> &CacheLevel {
        &self.llc
    }
}

/// Exact nine-slot topology denominator for one device route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityTopology {
    compute_unit_count: CapabilityFactSlot<Box<str>>,
    wave_width: CapabilityFactSlot<Box<str>>,
    cache_hierarchy: CacheHierarchy,
    shared_memory_size: CapabilityFactSlot<Box<str>>,
}

impl CapabilityTopology {
    /// Creates one complete topology denominator.
    pub fn new(
        compute_unit_count: CapabilityFactSlot<Box<str>>,
        wave_width: CapabilityFactSlot<Box<str>>,
        cache_hierarchy: CacheHierarchy,
        shared_memory_size: CapabilityFactSlot<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        validate_reported_positive_u64(&compute_unit_count)?;
        validate_reported_positive_u64(&wave_width)?;
        validate_reported_positive_u64(&shared_memory_size)?;
        Ok(Self {
            compute_unit_count,
            wave_width,
            cache_hierarchy,
            shared_memory_size,
        })
    }

    /// Returns the compute-unit-count fact.
    #[must_use]
    pub const fn compute_unit_count(&self) -> &CapabilityFactSlot<Box<str>> {
        &self.compute_unit_count
    }

    /// Returns the wave-width fact.
    #[must_use]
    pub const fn wave_width(&self) -> &CapabilityFactSlot<Box<str>> {
        &self.wave_width
    }

    /// Returns the cache hierarchy.
    #[must_use]
    pub const fn cache_hierarchy(&self) -> &CacheHierarchy {
        &self.cache_hierarchy
    }

    /// Returns the shared-memory-size fact.
    #[must_use]
    pub const fn shared_memory_size(&self) -> &CapabilityFactSlot<Box<str>> {
        &self.shared_memory_size
    }
}

fn validate_reported_positive_u64(
    slot: &CapabilityFactSlot<Box<str>>,
) -> Result<(), CapabilityContractError> {
    if let Some(value) = slot.value() {
        require_positive_u64(value)?;
    }
    Ok(())
}
