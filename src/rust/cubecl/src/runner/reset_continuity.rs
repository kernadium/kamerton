//! Runner-owned immutable reset continuity, separate from live optimizer adoption.

use super::CubeClTrainingAdoptionError;
use crate::optimizer::{
    OptimizerNeuronResetGenerationLedger, OptimizerResetPublication, encode_ledger,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::reset::ResetContinuitySnapshot;

pub(super) enum ResetContinuity {
    Initial {
        ledger: OptimizerNeuronResetGenerationLedger,
        payload: Vec<u8>,
        sha256: String,
    },
    Completed(Box<OptimizerResetPublication>),
}

impl ResetContinuity {
    pub(super) fn initial(
        ledger: OptimizerNeuronResetGenerationLedger,
    ) -> Result<Self, CubeClTrainingAdoptionError> {
        let payload = encode_ledger(&ledger)?;
        let sha256 = sha256_hex(&payload);
        Ok(Self::Initial {
            ledger,
            payload,
            sha256,
        })
    }

    pub(super) const fn ledger(&self) -> &OptimizerNeuronResetGenerationLedger {
        match self {
            Self::Initial { ledger, .. } => ledger,
            Self::Completed(publication) => publication.neuron_reset_ledger(),
        }
    }

    pub(super) fn payload(&self) -> &[u8] {
        match self {
            Self::Initial { payload, .. } => payload,
            Self::Completed(publication) => publication.generation_ledger_payload(),
        }
    }

    pub(super) fn sha256(&self) -> &str {
        match self {
            Self::Initial { sha256, .. } => sha256,
            Self::Completed(publication) => publication.generation_ledger_sha256(),
        }
    }

    pub(super) fn snapshot(&self) -> ResetContinuitySnapshot<'_> {
        ResetContinuitySnapshot {
            generation_ledger_payload: self.payload(),
            generation_ledger_sha256: self.sha256(),
            initialization_event_identity_sha256: self
                .ledger()
                .initialization_event_identity_sha256(),
        }
    }

    pub(super) const fn publication(&self) -> Option<&OptimizerResetPublication> {
        match self {
            Self::Initial { .. } => None,
            Self::Completed(publication) => Some(publication),
        }
    }
}
