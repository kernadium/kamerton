//! Closed neuron-reset-generation ledger value and authenticated codec over shared contracts.

use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, NeuronResetGenerationLedgerError,
    decode_neuron_reset_generation_ledger, encode_neuron_reset_generation_ledger,
    maximum_neuron_reset_generation_ledger_byte_count,
};
use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};

use super::OptimizerStateLoadError;
use super::load_artifact::PayloadIdentity;

pub use kamerton_contracts::v1::MAXIMUM_NEURON_RESET_GENERATION;

/// One positive committed generation for a block-intermediate slice.
pub type OptimizerNeuronResetGenerationEntry = NeuronResetGenerationEntry;

/// Immutable canonical sparse generation ledger loaded beside optimizer state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerNeuronResetGenerationLedger(NeuronResetGenerationLedger);

impl OptimizerNeuronResetGenerationLedger {
    pub(super) fn from_entries(
        initialization_event_identity_sha256: &str,
        entries: Vec<OptimizerNeuronResetGenerationEntry>,
    ) -> Result<Self, OptimizerStateLoadError> {
        NeuronResetGenerationLedger::new(initialization_event_identity_sha256, entries)
            .map(Self)
            .map_err(map_ledger_error)
    }

    /// Creates the sole empty ledger rooted at one authenticated initialization lineage.
    ///
    /// Fresh initialization roots the ledger at the ordinary initialization record's SHA-256;
    /// every later ledger descends from that root through committed resets.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerStateLoadError::InvalidLedger`] when the lineage identity is not
    /// lowercase SHA-256.
    pub fn root(
        initialization_event_identity_sha256: &str,
    ) -> Result<Self, OptimizerStateLoadError> {
        NeuronResetGenerationLedger::root(initialization_event_identity_sha256)
            .map(Self)
            .map_err(map_ledger_error)
    }

    /// Returns the initialization-event identity anchoring reset continuity.
    #[must_use]
    pub fn initialization_event_identity_sha256(&self) -> &str {
        self.0.initialization_event_identity_sha256()
    }

    /// Returns the complete numerically ordered sparse entries.
    #[must_use]
    pub fn entries(&self) -> &[OptimizerNeuronResetGenerationEntry] {
        self.0.entries()
    }
}

pub(super) fn decode_ledger(
    model: &ModelConfiguration,
    bytes: &[u8],
    identity: &PayloadIdentity,
) -> Result<OptimizerNeuronResetGenerationLedger, OptimizerStateLoadError> {
    authenticate_ledger(model, bytes, identity)?;
    let ledger = decode_neuron_reset_generation_ledger(bytes).map_err(map_ledger_error)?;
    let block_count = u64::try_from(model.block_count())
        .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    if ledger.entries().iter().any(|entry| {
        entry.block_number() >= block_count || entry.intermediate_index() >= intermediate_width
    }) {
        return Err(OptimizerStateLoadError::InvalidLedger);
    }
    Ok(OptimizerNeuronResetGenerationLedger(ledger))
}

pub(crate) fn encode_ledger(
    ledger: &OptimizerNeuronResetGenerationLedger,
) -> Result<Vec<u8>, OptimizerStateLoadError> {
    encode_neuron_reset_generation_ledger(&ledger.0).map_err(map_ledger_error)
}

fn authenticate_ledger(
    model: &ModelConfiguration,
    bytes: &[u8],
    identity: &PayloadIdentity,
) -> Result<(), OptimizerStateLoadError> {
    let block_count = u64::try_from(model.block_count())
        .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let maximum =
        maximum_neuron_reset_generation_ledger_byte_count(block_count, intermediate_width)
            .map_err(map_ledger_error)?;
    if identity.byte_count() == 0 || identity.byte_count() > maximum {
        return Err(OptimizerStateLoadError::LedgerExtentOutOfBounds);
    }
    let actual =
        u64::try_from(bytes.len()).map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    if actual != identity.byte_count() {
        return Err(OptimizerStateLoadError::MemberByteCountMismatch {
            role: "neuron reset ledger",
            declared: identity.byte_count(),
            actual,
        });
    }
    if !sha256_hex_eq_constant_time(&sha256_hex(bytes), identity.sha256()) {
        return Err(OptimizerStateLoadError::LedgerAuthenticationFailed);
    }
    Ok(())
}

const fn map_ledger_error(error: NeuronResetGenerationLedgerError) -> OptimizerStateLoadError {
    match error {
        NeuronResetGenerationLedgerError::InvalidLedger => OptimizerStateLoadError::InvalidLedger,
        NeuronResetGenerationLedgerError::ExtentOverflow => {
            OptimizerStateLoadError::ResourceBudgetOverflow
        }
        NeuronResetGenerationLedgerError::AllocationFailed => {
            OptimizerStateLoadError::AllocationFailed
        }
    }
}
