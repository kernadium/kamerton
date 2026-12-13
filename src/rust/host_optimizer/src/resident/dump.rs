//! Shared owned and borrowed resident optimizer checkpoint artifact envelopes.

use core::num::TryFromIntError;

use kamerton_cryptography::sha256_hex;

/// Borrowed exact members and external descriptor identity for one checkpoint load request.
#[derive(Clone, Copy, Debug)]
pub struct OptimizerStateLoadArtifacts<'bytes> {
    descriptor_bytes: &'bytes [u8],
    state_tensorpack_bytes: &'bytes [u8],
    neuron_reset_ledger_bytes: &'bytes [u8],
    descriptor_byte_count: u64,
    descriptor_sha256: &'bytes str,
}

impl<'bytes> OptimizerStateLoadArtifacts<'bytes> {
    /// Captures all three canonical checkpoint members and the outer descriptor identity.
    #[must_use]
    pub const fn new(
        descriptor_bytes: &'bytes [u8],
        state_tensorpack_bytes: &'bytes [u8],
        neuron_reset_ledger_bytes: &'bytes [u8],
        descriptor_byte_count: u64,
        descriptor_sha256: &'bytes str,
    ) -> Self {
        Self {
            descriptor_bytes,
            state_tensorpack_bytes,
            neuron_reset_ledger_bytes,
            descriptor_byte_count,
            descriptor_sha256,
        }
    }

    /// Returns the borrowed canonical outer descriptor bytes.
    #[must_use]
    pub const fn descriptor_bytes(self) -> &'bytes [u8] {
        self.descriptor_bytes
    }

    /// Returns the borrowed canonical optimizer-state TensorPack bytes.
    #[must_use]
    pub const fn state_tensorpack_bytes(self) -> &'bytes [u8] {
        self.state_tensorpack_bytes
    }

    /// Returns the borrowed canonical neuron-reset-generation ledger bytes.
    #[must_use]
    pub const fn neuron_reset_ledger_bytes(self) -> &'bytes [u8] {
        self.neuron_reset_ledger_bytes
    }

    /// Returns the containing-boundary descriptor byte count.
    #[must_use]
    pub const fn descriptor_byte_count(self) -> u64 {
        self.descriptor_byte_count
    }

    /// Returns the containing-boundary descriptor SHA-256 identity.
    #[must_use]
    pub const fn descriptor_sha256(self) -> &'bytes str {
        self.descriptor_sha256
    }
}

/// One complete privately staged optimizer-state checkpoint and its outer identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateDump {
    descriptor_bytes: Vec<u8>,
    state_tensorpack_bytes: Vec<u8>,
    neuron_reset_ledger_bytes: Vec<u8>,
    descriptor_byte_count: u64,
    descriptor_sha256: String,
    state_tensorpack_sha256: String,
    neuron_reset_ledger_sha256: String,
}

/// Owned members and exact pre-computed SHA-256 identities transferred from [`OptimizerStateDump`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateDumpParts {
    /// Exact canonical outer descriptor bytes.
    pub descriptor_bytes: Vec<u8>,
    /// Exact canonical optimizer-state TensorPack bytes.
    pub state_tensorpack_bytes: Vec<u8>,
    /// Exact canonical neuron-reset-generation ledger bytes.
    pub neuron_reset_ledger_bytes: Vec<u8>,
    /// Exact positive outer descriptor byte count.
    pub descriptor_byte_count: u64,
    /// Lowercase SHA-256 identity of `descriptor_bytes`.
    pub descriptor_sha256: String,
    /// Lowercase SHA-256 identity of `state_tensorpack_bytes`.
    pub state_tensorpack_sha256: String,
    /// Lowercase SHA-256 identity of `neuron_reset_ledger_bytes`.
    pub neuron_reset_ledger_sha256: String,
}

impl OptimizerStateDump {
    /// Packages owned canonical dump members and derives the outer byte count and SHA-256 identity.
    ///
    /// # Errors
    ///
    /// Returns [`TryFromIntError`] when the descriptor byte length cannot be represented as `u64`.
    pub fn from_owned(
        descriptor_bytes: Vec<u8>,
        state_tensorpack_bytes: Vec<u8>,
        neuron_reset_ledger_bytes: Vec<u8>,
    ) -> Result<Self, TryFromIntError> {
        let state_tensorpack_sha256 = sha256_hex(&state_tensorpack_bytes);
        let neuron_reset_ledger_sha256 = sha256_hex(&neuron_reset_ledger_bytes);
        Self::from_owned_with_member_sha256s(
            descriptor_bytes,
            state_tensorpack_bytes,
            neuron_reset_ledger_bytes,
            state_tensorpack_sha256,
            neuron_reset_ledger_sha256,
        )
    }

    /// Packages owned canonical dump members reusing the exact SHA-256 digests already computed
    /// over `state_tensorpack_bytes` and `neuron_reset_ledger_bytes` in memory.
    ///
    /// # Errors
    ///
    /// Returns [`TryFromIntError`] when the descriptor byte length cannot be represented as `u64`.
    pub fn from_owned_with_member_sha256s(
        descriptor_bytes: Vec<u8>,
        state_tensorpack_bytes: Vec<u8>,
        neuron_reset_ledger_bytes: Vec<u8>,
        state_tensorpack_sha256: String,
        neuron_reset_ledger_sha256: String,
    ) -> Result<Self, TryFromIntError> {
        let descriptor_byte_count = u64::try_from(descriptor_bytes.len())?;
        let descriptor_sha256 = sha256_hex(&descriptor_bytes);
        Ok(Self {
            descriptor_bytes,
            state_tensorpack_bytes,
            neuron_reset_ledger_bytes,
            descriptor_byte_count,
            descriptor_sha256,
            state_tensorpack_sha256,
            neuron_reset_ledger_sha256,
        })
    }

    /// Returns the exact canonical outer descriptor bytes.
    #[must_use]
    pub fn descriptor_bytes(&self) -> &[u8] {
        &self.descriptor_bytes
    }

    /// Returns the exact canonical optimizer-state TensorPack bytes.
    #[must_use]
    pub fn state_tensorpack_bytes(&self) -> &[u8] {
        &self.state_tensorpack_bytes
    }

    /// Returns the exact canonical neuron-reset-generation ledger bytes.
    #[must_use]
    pub fn neuron_reset_ledger_bytes(&self) -> &[u8] {
        &self.neuron_reset_ledger_bytes
    }

    /// Returns the exact positive outer descriptor byte count.
    #[must_use]
    pub const fn descriptor_byte_count(&self) -> u64 {
        self.descriptor_byte_count
    }

    /// Returns the lowercase SHA-256 identity of the complete outer descriptor.
    #[must_use]
    pub fn descriptor_sha256(&self) -> &str {
        &self.descriptor_sha256
    }

    /// Returns the lowercase SHA-256 identity of the complete optimizer-state TensorPack.
    #[must_use]
    pub fn state_tensorpack_sha256(&self) -> &str {
        &self.state_tensorpack_sha256
    }

    /// Returns the lowercase SHA-256 identity of the complete neuron-reset-generation ledger.
    #[must_use]
    pub fn neuron_reset_ledger_sha256(&self) -> &str {
        &self.neuron_reset_ledger_sha256
    }

    /// Borrows all three members through the authenticated load boundary without copying.
    #[must_use]
    pub fn as_load_artifacts(&self) -> OptimizerStateLoadArtifacts<'_> {
        OptimizerStateLoadArtifacts::new(
            &self.descriptor_bytes,
            &self.state_tensorpack_bytes,
            &self.neuron_reset_ledger_bytes,
            self.descriptor_byte_count,
            &self.descriptor_sha256,
        )
    }

    /// Transfers all three canonical checkpoint members and outer identity without copying.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, Vec<u8>, u64, String) {
        (
            self.descriptor_bytes,
            self.state_tensorpack_bytes,
            self.neuron_reset_ledger_bytes,
            self.descriptor_byte_count,
            self.descriptor_sha256,
        )
    }

    /// Transfers all three canonical checkpoint members together with their exact SHA-256 digests.
    #[must_use]
    pub fn into_parts_with_member_sha256s(self) -> OptimizerStateDumpParts {
        OptimizerStateDumpParts {
            descriptor_bytes: self.descriptor_bytes,
            state_tensorpack_bytes: self.state_tensorpack_bytes,
            neuron_reset_ledger_bytes: self.neuron_reset_ledger_bytes,
            descriptor_byte_count: self.descriptor_byte_count,
            descriptor_sha256: self.descriptor_sha256,
            state_tensorpack_sha256: self.state_tensorpack_sha256,
            neuron_reset_ledger_sha256: self.neuron_reset_ledger_sha256,
        }
    }
}
