//! Runner ownership of one shared backend-free OPT-AGE-001 reset-continuity root.

use kamerton_contracts::v1::{
    NeuronResetGenerationLedger, NeuronResetGenerationLedgerError,
    encode_neuron_reset_generation_ledger,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::reset::ResetContinuitySnapshot;

use crate::optimizer::OptimizerResetPublication;

use super::BurnTrainingError;

#[derive(Debug)]
pub(super) enum BurnResetContinuity {
    Base {
        ledger: NeuronResetGenerationLedger,
        payload: Vec<u8>,
        sha256: String,
    },
    Completed(Box<OptimizerResetPublication>),
}

impl BurnResetContinuity {
    pub(super) fn initial(
        initialization_event_identity_sha256: &str,
    ) -> Result<Self, BurnTrainingError> {
        let ledger = NeuronResetGenerationLedger::root(initialization_event_identity_sha256)
            .map_err(map_ledger_error)?;
        let payload = encode_neuron_reset_generation_ledger(&ledger).map_err(map_ledger_error)?;
        let sha256 = sha256_hex(&payload);
        Ok(Self::Base {
            ledger,
            payload,
            sha256,
        })
    }

    pub(super) fn initialization_event_identity_sha256(&self) -> &str {
        self.ledger().initialization_event_identity_sha256()
    }

    pub(super) const fn from_authenticated_parts(
        ledger: NeuronResetGenerationLedger,
        payload: Vec<u8>,
        sha256: String,
    ) -> Self {
        Self::Base {
            ledger,
            payload,
            sha256,
        }
    }

    pub(super) fn completed(publication: OptimizerResetPublication) -> Self {
        Self::Completed(Box::new(publication))
    }

    pub(super) const fn ledger(&self) -> &NeuronResetGenerationLedger {
        match self {
            Self::Base { ledger, .. } => ledger,
            Self::Completed(publication) => publication.neuron_reset_ledger(),
        }
    }

    pub(super) fn payload(&self) -> &[u8] {
        match self {
            Self::Base { payload, .. } => payload,
            Self::Completed(publication) => publication.generation_ledger_payload(),
        }
    }

    pub(super) fn sha256(&self) -> &str {
        match self {
            Self::Base { sha256, .. } => sha256,
            Self::Completed(publication) => publication.generation_ledger_sha256(),
        }
    }

    pub(super) fn snapshot(&self) -> ResetContinuitySnapshot<'_> {
        ResetContinuitySnapshot {
            generation_ledger_payload: self.payload(),
            generation_ledger_sha256: self.sha256(),
            initialization_event_identity_sha256: self.initialization_event_identity_sha256(),
        }
    }

    pub(super) const fn publication(&self) -> Option<&OptimizerResetPublication> {
        match self {
            Self::Base { .. } => None,
            Self::Completed(publication) => Some(publication),
        }
    }
}

fn map_ledger_error(error: NeuronResetGenerationLedgerError) -> BurnTrainingError {
    match error {
        NeuronResetGenerationLedgerError::InvalidLedger => {
            BurnTrainingError::InvalidInitializationEventIdentity
        }
        NeuronResetGenerationLedgerError::ExtentOverflow
        | NeuronResetGenerationLedgerError::AllocationFailed => BurnTrainingError::AllocationFailed,
    }
}

#[cfg(test)]
mod when_reset_continuity_is_initialized_tests {
    use super::*;

    const INITIALIZATION_IDENTITY: &str =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const LEDGER_SHA256: &str = "6054a3e805f3734b6cc8177a3e1b8d8acc13e551743bbfa1d224fe365d337d11";

    #[test]
    fn should_encode_exact_empty_ledger_when_continuity_is_initialized()
    -> Result<(), BurnTrainingError> {
        // Given: a caller-authenticated initialization-event identity with an independently known
        // root.
        let continuity = BurnResetContinuity::initial(INITIALIZATION_IDENTITY)?;

        // When: the runner exposes the new lineage's canonical continuity bytes.
        let expected = format!(
            "{{\"initialization_event_identity_sha256\":\"{INITIALIZATION_IDENTITY}\",\"neuron_reset_generation_entries\":[],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}}"
        );

        // Then: the exact empty ledger and its independent digest bind that initialization event.
        assert_eq!(
            continuity.initialization_event_identity_sha256(),
            INITIALIZATION_IDENTITY
        );
        assert_eq!(continuity.payload(), expected.as_bytes());
        assert_eq!(continuity.sha256(), LEDGER_SHA256);
        Ok(())
    }

    #[test]
    fn should_refuse_noncanonical_initialization_identity_before_continuity_exists() {
        // Given: an uppercase digest that is not the canonical form of an event identity.
        let invalid = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";

        // When: runner continuity construction validates the lineage-root identity.
        let observed = BurnResetContinuity::initial(invalid);

        // Then: no payload or digest can become observable from the invalid identity.
        assert!(matches!(
            observed,
            Err(BurnTrainingError::InvalidInitializationEventIdentity)
        ));
    }
}
