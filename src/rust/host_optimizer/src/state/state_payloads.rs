//! Owned complete values crossing the whole-byte optimizer-state boundary.

use super::state_artifact::MAXIMUM_DESCRIPTOR_BYTE_COUNT;
use super::{NeuronResetGenerationLedger, OptimizerState, OptimizerStateCodecError};

pub(super) const MAXIMUM_MEMBER_BYTE_COUNT: u64 = 16 * 1024 * 1024;
pub(super) const MAXIMUM_STATE_TENSORPACK_BYTE_COUNT: u64 = isize::MAX as u64;

/// One complete nonpersisted optimizer-state adoption candidate.
#[derive(Debug)]
pub struct OptimizerStateAndLedger {
    optimizer_state: OptimizerState,
    neuron_reset_generation_ledger: NeuronResetGenerationLedger,
}

impl OptimizerStateAndLedger {
    /// Combines a complete optimizer state with its immutable reset-continuity ledger.
    #[must_use]
    pub const fn new(
        optimizer_state: OptimizerState,
        neuron_reset_generation_ledger: NeuronResetGenerationLedger,
    ) -> Self {
        Self {
            optimizer_state,
            neuron_reset_generation_ledger,
        }
    }

    /// Returns the complete optimizer state.
    #[must_use]
    pub const fn optimizer_state(&self) -> &OptimizerState {
        &self.optimizer_state
    }

    /// Returns the reset-continuity ledger.
    #[must_use]
    pub const fn neuron_reset_generation_ledger(&self) -> &NeuronResetGenerationLedger {
        &self.neuron_reset_generation_ledger
    }

    /// Transfers both complete values without copying.
    #[must_use]
    pub fn into_parts(self) -> (OptimizerState, NeuronResetGenerationLedger) {
        (self.optimizer_state, self.neuron_reset_generation_ledger)
    }
}

/// Owned compatibility form of the authenticated three-member artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateArtifactPayloads {
    descriptor_bytes: Vec<u8>,
    state_tensorpack_bytes: Vec<u8>,
    neuron_reset_generation_ledger_bytes: Vec<u8>,
}

impl OptimizerStateArtifactPayloads {
    /// Captures three hostile caller-owned byte slices into private bounded storage.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when any member is empty or exceeds its compatibility bound.
    pub fn capture(
        descriptor_bytes: &[u8],
        state_tensorpack_bytes: &[u8],
        neuron_reset_generation_ledger_bytes: &[u8],
    ) -> Result<Self, OptimizerStateCodecError> {
        require_extent(descriptor_bytes, MAXIMUM_DESCRIPTOR_BYTE_COUNT)?;
        require_extent(state_tensorpack_bytes, MAXIMUM_STATE_TENSORPACK_BYTE_COUNT)?;
        require_extent(
            neuron_reset_generation_ledger_bytes,
            MAXIMUM_MEMBER_BYTE_COUNT,
        )?;
        Self::from_owned(
            copy_member(descriptor_bytes)?,
            copy_member(state_tensorpack_bytes)?,
            copy_member(neuron_reset_generation_ledger_bytes)?,
        )
    }

    /// Returns the exact outer descriptor bytes.
    #[must_use]
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.descriptor_bytes
    }

    /// Returns the exact state TensorPack member bytes.
    #[must_use]
    pub fn state_tensorpack_bytes(&self) -> &[u8] {
        &self.state_tensorpack_bytes
    }

    /// Returns the exact neuron-reset-generation ledger member bytes.
    #[must_use]
    pub fn neuron_reset_generation_ledger_bytes(&self) -> &[u8] {
        &self.neuron_reset_generation_ledger_bytes
    }

    /// Transfers all three complete members without copying.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            self.descriptor_bytes,
            self.state_tensorpack_bytes,
            self.neuron_reset_generation_ledger_bytes,
        )
    }

    pub(super) fn from_owned(
        descriptor_bytes: Vec<u8>,
        state_tensorpack_bytes: Vec<u8>,
        neuron_reset_generation_ledger_bytes: Vec<u8>,
    ) -> Result<Self, OptimizerStateCodecError> {
        require_extent(&descriptor_bytes, MAXIMUM_DESCRIPTOR_BYTE_COUNT)?;
        require_extent(&state_tensorpack_bytes, MAXIMUM_STATE_TENSORPACK_BYTE_COUNT)?;
        require_extent(
            &neuron_reset_generation_ledger_bytes,
            MAXIMUM_MEMBER_BYTE_COUNT,
        )?;
        Ok(Self {
            descriptor_bytes,
            state_tensorpack_bytes,
            neuron_reset_generation_ledger_bytes,
        })
    }
}

fn copy_member(bytes: &[u8]) -> Result<Vec<u8>, OptimizerStateCodecError> {
    let mut copied = Vec::new();
    copied
        .try_reserve_exact(bytes.len())
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    copied.extend_from_slice(bytes);
    Ok(copied)
}

fn require_extent(bytes: &[u8], maximum: u64) -> Result<(), OptimizerStateCodecError> {
    let byte_count =
        u64::try_from(bytes.len()).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if byte_count == 0 || byte_count > maximum {
        return Err(OptimizerStateCodecError::PayloadExtentOutOfBounds);
    }
    Ok(())
}
