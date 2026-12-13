//! Shared resident optimizer-reset request assembly for Burn and CubeCL runners.

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::{OptimizerResetAuthorityValues, OptimizerResetCoordinate};

use super::ResidentResetRequest;
use crate::{RESET_CONFIGURATION_IDENTITY, neuron_reset_prng_identity};

/// Borrowed continuity ledger snapshot carried by a live resident training state.
#[derive(Clone, Copy, Debug)]
pub struct ResetContinuitySnapshot<'input> {
    /// Canonical serialized bytes of the prior neuron-reset generation ledger.
    pub generation_ledger_payload: &'input [u8],
    /// Lowercase SHA-256 digest of `generation_ledger_payload`.
    pub generation_ledger_sha256: &'input str,
    /// Initialization-event SHA-256 anchoring the reset lineage.
    pub initialization_event_identity_sha256: &'input str,
}

/// Borrowed live configuration, initialization lineage, generation, and continuity snapshot.
#[derive(Clone, Copy, Debug)]
pub struct ResetStateSnapshot<'input> {
    /// Authenticated active configuration owning the canonical configuration digest.
    pub configuration: &'input AdmittedConfiguration,
    /// Authenticated ordinary training initialization record owning the source seed and lineage.
    pub initialization_record: &'input InitializationRecord,
    /// Current authenticated parameter-generation identity.
    pub current_parameter_generation_id: &'input str,
    /// Current continuity ledger bytes, digest, and lineage root.
    pub continuity: ResetContinuitySnapshot<'input>,
}

/// Borrowed action coordinates and external action/policy digests for one reset request.
#[derive(Clone, Copy, Debug)]
pub struct ResetActionSelection<'input> {
    /// Selected neuron-reset coordinates in canonical ascending order.
    pub selected_coordinates: &'input [OptimizerResetCoordinate],
    /// Authenticated reset-action identity digest.
    pub action_identity_sha256: &'input str,
    /// Optional authenticated reset-policy identity digest.
    pub policy_identity_sha256: Option<&'input str>,
}

/// Owned parameter-seed and PRNG authority values resolved once for a reset request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedResetAuthority {
    parameter_seed_identity: String,
    neuron_reset_prng_id: &'static str,
}

impl ResolvedResetAuthority {
    /// Formats the canonical seed identity and resolves the consumed neuron-reset PRNG identity.
    ///
    /// # Errors
    ///
    /// Returns the static authority refusal label if the consumed neuron-reset PRNG identity
    /// cannot be resolved.
    pub fn resolve(initialization_record: &InitializationRecord) -> Result<Self, &'static str> {
        Ok(Self {
            parameter_seed_identity: format!("0x{:016x}", initialization_record.parameter_seed()),
            neuron_reset_prng_id: neuron_reset_prng_identity()?,
        })
    }

    /// Assembles one infallible [`ResidentResetRequest`] from `state` and `selection`.
    #[must_use]
    pub fn request<'input>(
        &'input self,
        state: ResetStateSnapshot<'input>,
        selection: ResetActionSelection<'input>,
    ) -> ResidentResetRequest<'input> {
        ResidentResetRequest::new(
            state.initialization_record,
            selection.selected_coordinates,
            state.continuity.generation_ledger_payload,
            OptimizerResetAuthorityValues {
                configuration_identity: RESET_CONFIGURATION_IDENTITY,
                configuration_sha256: state.configuration.configuration_sha256(),
                current_parameter_generation_id: state.current_parameter_generation_id,
                parameter_seed_identity: &self.parameter_seed_identity,
                generation_ledger_sha256: state.continuity.generation_ledger_sha256,
                initialization_event_identity_sha256: state
                    .continuity
                    .initialization_event_identity_sha256,
                action_identity_sha256: selection.action_identity_sha256,
                policy_identity_sha256: selection.policy_identity_sha256,
                neuron_reset_prng_id: self.neuron_reset_prng_id,
            },
        )
    }
}

#[cfg(test)]
mod when_optimizer_reset_request_is_built_tests {
    use super::*;
    use kamerton_configuration::test_support::{TRAINING, TRAINING_SHA256, initialization_record};

    #[test]
    fn should_assemble_resident_reset_request_with_canonical_seed_and_authorities()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: an admitted configuration, initialization record, continuity snapshot, and selection.
        let configuration = AdmittedConfiguration::admit(
            TRAINING,
            TRAINING.len() as u64,
            TRAINING_SHA256.as_str(),
        )?;
        let record = initialization_record(configuration.model_configuration(), 0x2a)?;
        let coordinates = [OptimizerResetCoordinate::new(0, 1)];
        let state = ResetStateSnapshot {
            configuration: &configuration,
            initialization_record: &record,
            current_parameter_generation_id: "generation-digest",
            continuity: ResetContinuitySnapshot {
                generation_ledger_payload: b"{}",
                generation_ledger_sha256: "ledger-digest",
                initialization_event_identity_sha256: "init-digest",
            },
        };
        let selection = ResetActionSelection {
            selected_coordinates: &coordinates,
            action_identity_sha256: "action-digest",
            policy_identity_sha256: Some("policy-digest"),
        };

        // When: resolving the reset authority and assembling a ResidentResetRequest.
        let authority = ResolvedResetAuthority::resolve(&record)?;
        let request = authority.request(state, selection);

        // Then: every authority field, canonical seed format, coordinate slice, and payload matches.
        assert_eq!(request.initialization_record, &record);
        assert_eq!(request.selected_coordinates, &coordinates);
        assert_eq!(request.generation_ledger_payload, b"{}");
        assert_eq!(
            request.authorities.configuration_identity,
            RESET_CONFIGURATION_IDENTITY
        );
        assert_eq!(
            request.authorities.configuration_sha256,
            configuration.configuration_sha256()
        );
        assert_eq!(
            request.authorities.current_parameter_generation_id,
            "generation-digest"
        );
        assert_eq!(
            request.authorities.parameter_seed_identity,
            "0x000000000000002a"
        );
        assert_eq!(
            request.authorities.generation_ledger_sha256,
            "ledger-digest"
        );
        assert_eq!(
            request.authorities.initialization_event_identity_sha256,
            "init-digest"
        );
        assert_eq!(request.authorities.action_identity_sha256, "action-digest");
        assert_eq!(
            request.authorities.policy_identity_sha256,
            Some("policy-digest")
        );
        assert_eq!(
            request.authorities.neuron_reset_prng_id,
            neuron_reset_prng_identity()?
        );
        Ok(())
    }
}
