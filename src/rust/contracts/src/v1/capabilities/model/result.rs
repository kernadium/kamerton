//! Complete capability result and optional executed resident-forward observation.

use super::{CapabilityDeviceRow, CapabilityPredicateRow};
use crate::v1::capabilities::scalar_validation::{require_identity, require_sha256};
use crate::v1::capabilities::validation::validate_result;
use crate::v1::capabilities::{
    CapabilityContractError, CapabilityRegistry, TrainingStateResidencyInventory,
};

/// Complete protocol-1.0 capability result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilitiesResult {
    dtype_denominator_id: Box<str>,
    selftest_fixture_roster_sha256: Box<str>,
    device_rows: Box<[CapabilityDeviceRow]>,
    predicate_rows: Box<[CapabilityPredicateRow]>,
    training_state_residency: TrainingStateResidencyInventory,
    resident_forward_sequence: Option<TrainingStateResidencyInventory>,
}

impl CapabilitiesResult {
    /// Owns and structurally validates one complete capability result.
    pub fn new(
        dtype_denominator_id: impl Into<Box<str>>,
        selftest_fixture_roster_sha256: impl Into<Box<str>>,
        device_rows: Vec<CapabilityDeviceRow>,
        predicate_rows: Vec<CapabilityPredicateRow>,
        training_state_residency: TrainingStateResidencyInventory,
        registry: &CapabilityRegistry,
    ) -> Result<Self, CapabilityContractError> {
        let dtype_denominator_id = dtype_denominator_id.into();
        require_identity(&dtype_denominator_id)?;
        let selftest_fixture_roster_sha256 = selftest_fixture_roster_sha256.into();
        require_sha256(&selftest_fixture_roster_sha256)?;
        let result = Self {
            dtype_denominator_id,
            selftest_fixture_roster_sha256,
            device_rows: device_rows.into_boxed_slice(),
            predicate_rows: predicate_rows.into_boxed_slice(),
            training_state_residency,
            resident_forward_sequence: None,
        };
        validate_result(&result, registry)?;
        Ok(result)
    }

    /// Returns the protocol-owned dtype denominator identity.
    #[must_use]
    pub fn dtype_denominator_id(&self) -> &str {
        &self.dtype_denominator_id
    }

    /// Returns the build-owned declared selftest roster digest, without claiming execution.
    #[must_use]
    pub fn selftest_fixture_roster_sha256(&self) -> &str {
        &self.selftest_fixture_roster_sha256
    }

    /// Returns complete device rows in canonical order.
    #[must_use]
    pub fn device_rows(&self) -> &[CapabilityDeviceRow] {
        &self.device_rows
    }

    /// Returns complete predicate rows in canonical order.
    #[must_use]
    pub fn predicate_rows(&self) -> &[CapabilityPredicateRow] {
        &self.predicate_rows
    }

    /// Returns the engine-selected property over its exact build-owned execution denominator.
    #[must_use]
    pub const fn training_state_residency(&self) -> &TrainingStateResidencyInventory {
        &self.training_state_residency
    }

    /// Attaches an executed resident-forward observation over the identical build-owned roster.
    pub fn with_resident_forward_sequence(
        mut self,
        observed: TrainingStateResidencyInventory,
    ) -> Result<Self, CapabilityContractError> {
        let routes: Vec<_> = self
            .training_state_residency
            .rows()
            .iter()
            .map(|row| row.resolved_execution().clone())
            .collect();
        observed.require_denominator(&routes)?;
        self.resident_forward_sequence = Some(observed);
        Ok(self)
    }

    /// Borrows optional executed inference support; omission is nonaffirmative.
    #[must_use]
    pub const fn resident_forward_sequence(&self) -> Option<&TrainingStateResidencyInventory> {
        self.resident_forward_sequence.as_ref()
    }

    /// Binds an optional advertised resident observation to its authenticated evidence object.
    ///
    /// # Errors
    /// Refuses missing or changed execution/status rows; neither absent field proves support.
    pub fn require_resident_forward_observation(
        &self,
        evidence: &crate::v1::ProtocolJsonValue,
    ) -> Result<(), CapabilityContractError> {
        let observed = evidence
            .object_members()
            .and_then(|fields| {
                fields
                    .iter()
                    .find(|(name, _)| name.as_ref() == "resident_forward_sequence")
            })
            .map(|(_, value)| value);
        let advertised = self
            .resident_forward_sequence
            .as_ref()
            .map(TrainingStateResidencyInventory::to_protocol_json);
        if match (&advertised, observed) {
            (None, None) => false,
            (Some(left), Some(right)) => {
                let canonical = |value| {
                    crate::v1::canonicalize_protocol_json(value).map_err(|_| {
                        CapabilityContractError::new(
                            "resident_forward_observation_mismatch",
                            "resident observation is not canonical protocol JSON",
                        )
                    })
                };
                canonical(left)? != canonical(right)?
            }
            _ => true,
        } {
            return Err(CapabilityContractError::new(
                "resident_forward_observation_mismatch",
                "resident advertisement differs from authenticated execution observation",
            ));
        }
        Ok(())
    }
}
