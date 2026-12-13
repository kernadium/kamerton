//! Capability evidence references and their closed provenance-class variants.

use super::identity::{CapabilityDeviceKey, CapabilityPredicateReference, TargetIdentity};
use crate::v1::capabilities::scalar_validation::{
    CapabilityContractError, require_evidence_path, require_identity, require_json_pointer,
    require_positive_u64, require_rfc3339_utc, require_sha256,
};

/// Closed provenance-class union resolving one capability fact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityEvidenceReference {
    common: CapabilityEvidenceCommon,
    kind: CapabilityEvidenceKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CapabilityEvidenceCommon {
    evidence_path: Box<str>,
    evidence_media_type: Box<str>,
    evidence_byte_count: Box<str>,
    evidence_sha256: Box<str>,
    evidence_json_pointer: Box<str>,
    producer_argv: Box<[Box<str>]>,
    producer_identity_sha256: Box<str>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::v1::capabilities) enum CapabilityEvidenceKind {
    RuntimeQuery {
        query_id: Box<str>,
        executed_device_identity: CapabilityDeviceKey,
    },
    CompileTarget {
        target_identity: TargetIdentity,
        capability_predicate: CapabilityPredicateReference,
    },
    MeasuredForNamedTarget {
        named_target_id: Box<str>,
        measurement_id: Box<str>,
        owner: Box<str>,
        expiry: Box<str>,
        hardware_debt_registry_entry: Box<str>,
    },
}

/// Common evidence fields owned before selecting a provenance-class variant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityEvidenceValues {
    /// Canonical output-directory-relative evidence path.
    pub evidence_path: Box<str>,
    /// Retained evidence media type.
    pub evidence_media_type: Box<str>,
    /// Canonical positive-u64 evidence byte count.
    pub evidence_byte_count: Box<str>,
    /// Lowercase SHA-256 of retained evidence bytes.
    pub evidence_sha256: Box<str>,
    /// RFC 6901 pointer resolving the exact fact.
    pub evidence_json_pointer: Box<str>,
    /// Nonempty shell-free producer argument vector.
    pub producer_argv: Box<[Box<str>]>,
    /// Lowercase SHA-256 of producer source or build identity.
    pub producer_identity_sha256: Box<str>,
}

impl CapabilityEvidenceValues {
    /// Copies an explicit producer and artifact reference without selecting any predicate.
    #[must_use]
    pub fn from_artifact(
        artifact: &crate::v1::ArtifactReference,
        producer_argv: &[Box<str>],
        producer_identity_sha256: &str,
        pointer: impl Into<Box<str>>,
    ) -> Self {
        Self {
            evidence_path: artifact.path().into(),
            evidence_media_type: artifact.media_type().into(),
            evidence_byte_count: artifact.byte_count().into(),
            evidence_sha256: artifact.sha256().into(),
            evidence_json_pointer: pointer.into(),
            producer_argv: producer_argv.into(),
            producer_identity_sha256: producer_identity_sha256.into(),
        }
    }
}

impl CapabilityEvidenceReference {
    /// Creates an executed runtime-query evidence reference.
    pub fn runtime_query(
        values: CapabilityEvidenceValues,
        query_id: impl Into<Box<str>>,
        executed_device_identity: CapabilityDeviceKey,
    ) -> Result<Self, CapabilityContractError> {
        let query_id = query_id.into();
        require_identity(&query_id)?;
        Ok(Self {
            common: validate_evidence_values(values)?,
            kind: CapabilityEvidenceKind::RuntimeQuery {
                query_id,
                executed_device_identity,
            },
        })
    }

    /// Creates a compile-target evidence reference.
    pub fn compile_target(
        values: CapabilityEvidenceValues,
        target_identity: TargetIdentity,
        capability_predicate: CapabilityPredicateReference,
    ) -> Result<Self, CapabilityContractError> {
        Ok(Self {
            common: validate_evidence_values(values)?,
            kind: CapabilityEvidenceKind::CompileTarget {
                target_identity,
                capability_predicate,
            },
        })
    }

    /// Creates a measured-for-named-target evidence reference.
    pub fn measured_for_named_target(
        values: CapabilityEvidenceValues,
        named_target_id: impl Into<Box<str>>,
        measurement_id: impl Into<Box<str>>,
        owner: impl Into<Box<str>>,
        expiry: impl Into<Box<str>>,
        hardware_debt_registry_entry: impl Into<Box<str>>,
    ) -> Result<Self, CapabilityContractError> {
        let named_target_id = named_target_id.into();
        let measurement_id = measurement_id.into();
        let owner = owner.into();
        let expiry = expiry.into();
        let hardware_debt_registry_entry = hardware_debt_registry_entry.into();
        for value in [
            &named_target_id,
            &measurement_id,
            &owner,
            &hardware_debt_registry_entry,
        ] {
            require_identity(value)?;
        }
        require_rfc3339_utc(&expiry)?;
        Ok(Self {
            common: validate_evidence_values(values)?,
            kind: CapabilityEvidenceKind::MeasuredForNamedTarget {
                named_target_id,
                measurement_id,
                owner,
                expiry,
                hardware_debt_registry_entry,
            },
        })
    }

    /// Returns the selected provenance class.
    #[must_use]
    pub const fn provenance_class(&self) -> &'static str {
        match self.kind {
            CapabilityEvidenceKind::RuntimeQuery { .. } => "runtime_query",
            CapabilityEvidenceKind::CompileTarget { .. } => "compile_target",
            CapabilityEvidenceKind::MeasuredForNamedTarget { .. } => "measured_for_named_target",
        }
    }

    /// Returns the retained evidence path.
    #[must_use]
    pub fn evidence_path(&self) -> &str {
        &self.common.evidence_path
    }

    /// Returns the retained evidence media type.
    #[must_use]
    pub fn evidence_media_type(&self) -> &str {
        &self.common.evidence_media_type
    }

    /// Returns the canonical positive-u64 byte count.
    #[must_use]
    pub fn evidence_byte_count(&self) -> &str {
        &self.common.evidence_byte_count
    }

    /// Returns the evidence SHA-256.
    #[must_use]
    pub fn evidence_sha256(&self) -> &str {
        &self.common.evidence_sha256
    }

    /// Returns the evidence JSON pointer.
    #[must_use]
    pub fn evidence_json_pointer(&self) -> &str {
        &self.common.evidence_json_pointer
    }

    /// Returns the shell-free producer arguments.
    #[must_use]
    pub fn producer_argv(&self) -> &[Box<str>] {
        &self.common.producer_argv
    }

    /// Returns the fixed successful producer exit code.
    #[must_use]
    pub const fn producer_exit_code(&self) -> i32 {
        0
    }

    /// Returns the producer source/build SHA-256.
    #[must_use]
    pub fn producer_identity_sha256(&self) -> &str {
        &self.common.producer_identity_sha256
    }

    /// Returns the runtime query identity when selected.
    #[must_use]
    pub fn query_id(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::RuntimeQuery { query_id, .. } => Some(query_id),
            _ => None,
        }
    }

    /// Returns the executed device key when selected.
    #[must_use]
    pub fn executed_device_identity(&self) -> Option<&CapabilityDeviceKey> {
        match &self.kind {
            CapabilityEvidenceKind::RuntimeQuery {
                executed_device_identity,
                ..
            } => Some(executed_device_identity),
            _ => None,
        }
    }

    /// Returns the compile target identity when selected.
    #[must_use]
    pub fn target_identity(&self) -> Option<&TargetIdentity> {
        match &self.kind {
            CapabilityEvidenceKind::CompileTarget {
                target_identity, ..
            } => Some(target_identity),
            _ => None,
        }
    }

    /// Returns the compile predicate reference when selected.
    #[must_use]
    pub fn capability_predicate(&self) -> Option<&CapabilityPredicateReference> {
        match &self.kind {
            CapabilityEvidenceKind::CompileTarget {
                capability_predicate,
                ..
            } => Some(capability_predicate),
            _ => None,
        }
    }

    /// Returns the measured named-target identity when selected.
    #[must_use]
    pub fn named_target_id(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::MeasuredForNamedTarget {
                named_target_id, ..
            } => Some(named_target_id),
            _ => None,
        }
    }

    /// Returns the named-target measurement identity when selected.
    #[must_use]
    pub fn measurement_id(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::MeasuredForNamedTarget { measurement_id, .. } => {
                Some(measurement_id)
            }
            _ => None,
        }
    }

    /// Returns the named-target measurement owner when selected.
    #[must_use]
    pub fn owner(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::MeasuredForNamedTarget { owner, .. } => Some(owner),
            _ => None,
        }
    }

    /// Returns the named-target evidence expiry when selected.
    #[must_use]
    pub fn expiry(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::MeasuredForNamedTarget { expiry, .. } => Some(expiry),
            _ => None,
        }
    }

    /// Returns the hardware-debt registry entry when selected.
    #[must_use]
    pub fn hardware_debt_registry_entry(&self) -> Option<&str> {
        match &self.kind {
            CapabilityEvidenceKind::MeasuredForNamedTarget {
                hardware_debt_registry_entry,
                ..
            } => Some(hardware_debt_registry_entry),
            _ => None,
        }
    }

    pub(super) fn kind(&self) -> &CapabilityEvidenceKind {
        &self.kind
    }
}

fn validate_evidence_values(
    values: CapabilityEvidenceValues,
) -> Result<CapabilityEvidenceCommon, CapabilityContractError> {
    require_evidence_path(&values.evidence_path)?;
    require_identity(&values.evidence_media_type)?;
    require_positive_u64(&values.evidence_byte_count)?;
    require_sha256(&values.evidence_sha256)?;
    require_json_pointer(&values.evidence_json_pointer)?;
    if values.producer_argv.is_empty() {
        return Err(CapabilityContractError::new(
            "empty_producer_argv",
            "capability evidence producer argv must be nonempty",
        ));
    }
    for argument in &values.producer_argv {
        require_identity(argument)?;
    }
    require_sha256(&values.producer_identity_sha256)?;
    Ok(CapabilityEvidenceCommon {
        evidence_path: values.evidence_path,
        evidence_media_type: values.evidence_media_type,
        evidence_byte_count: values.evidence_byte_count,
        evidence_sha256: values.evidence_sha256,
        evidence_json_pointer: values.evidence_json_pointer,
        producer_argv: values.producer_argv,
        producer_identity_sha256: values.producer_identity_sha256,
    })
}

pub(in crate::v1::capabilities) fn evidence_kind(
    evidence: &CapabilityEvidenceReference,
) -> &CapabilityEvidenceKind {
    evidence.kind()
}
