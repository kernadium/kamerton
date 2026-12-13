//! Evidence-bearing booleans and disclosure-only dtype predicates stay disjoint.

use super::{CapabilityDeviceKey, CapabilityEvidenceReference};
use crate::v1::capabilities::scalar_validation::require_identity;
use crate::v1::capabilities::{CapabilityAnswer, CapabilityContractError, CapabilityRegistry};

/// One evidenced registered predicate value for an exact device route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityPredicateRow {
    device_key: CapabilityDeviceKey,
    predicate_id: Box<str>,
    predicate_value: CapabilityAnswer,
    evidence_reference: Option<CapabilityEvidenceReference>,
    missing_proof: Option<Box<str>>,
}

impl CapabilityPredicateRow {
    /// Creates one complete, registry-authenticated predicate row.
    pub fn new(
        device_key: CapabilityDeviceKey,
        predicate_id: impl Into<Box<str>>,
        predicate_value: impl Into<CapabilityAnswer>,
        evidence_reference: CapabilityEvidenceReference,
        registry: &CapabilityRegistry,
    ) -> Result<Self, CapabilityContractError> {
        let predicate_id = predicate_id.into();
        require_identity(&predicate_id)?;
        let _ = registry.require(&predicate_id)?;
        let predicate_value = predicate_value.into();
        if predicate_value == CapabilityAnswer::NotClaimed {
            return Err(error(
                "not_claimed_with_evidence",
                "not_claimed forbids an evidence reference",
            ));
        }
        Ok(Self {
            device_key,
            predicate_id,
            predicate_value,
            evidence_reference: Some(evidence_reference),
            missing_proof: None,
        })
    }

    /// Creates an unclaimed BF16/FP32 dtype answer with no fabricated evidence.
    pub fn not_claimed(
        device_key: CapabilityDeviceKey,
        predicate_id: impl Into<Box<str>>,
        missing_proof: impl Into<Box<str>>,
        registry: &CapabilityRegistry,
    ) -> Result<Self, CapabilityContractError> {
        let predicate_id = predicate_id.into();
        let registration = registry.require(&predicate_id)?;
        if !registration.is_dtype_answer() {
            return Err(error(
                "not_claimed_non_dtype_predicate",
                "not_claimed is limited to the three BF16/FP32 dtype questions",
            ));
        }
        let missing_proof = missing_proof.into();
        require_identity(&missing_proof)?;
        Ok(Self {
            device_key,
            predicate_id,
            predicate_value: CapabilityAnswer::NotClaimed,
            evidence_reference: None,
            missing_proof: Some(missing_proof),
        })
    }

    /// Returns the exact device route.
    #[must_use]
    pub const fn device_key(&self) -> &CapabilityDeviceKey {
        &self.device_key
    }

    /// Returns the shared predicate registration identity.
    #[must_use]
    pub fn predicate_id(&self) -> &str {
        &self.predicate_id
    }

    /// Returns the exact evaluated predicate value.
    #[must_use]
    pub const fn predicate_value(&self) -> CapabilityAnswer {
        self.predicate_value
    }

    /// Returns the evidence resolving the exact value.
    #[must_use]
    pub const fn evidence_reference(&self) -> Option<&CapabilityEvidenceReference> {
        self.evidence_reference.as_ref()
    }

    /// Returns the disclosure only for a not-claimed dtype answer.
    #[must_use]
    pub fn missing_proof(&self) -> Option<&str> {
        self.missing_proof.as_deref()
    }
}

fn error(code: &'static str, message: &'static str) -> CapabilityContractError {
    CapabilityContractError::new(code, message)
}
