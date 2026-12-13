//! Closed outer descriptor for one authenticated optimizer-state snapshot.

use crate::configuration::{OptimizerStateCompatibility, OptimizerVariant};

use super::OptimizerStateCodecError;

pub(super) use kamerton_configuration::MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT as MAXIMUM_DESCRIPTOR_BYTE_COUNT;

/// Exact identity of one nonempty contained optimizer-state member.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PayloadIdentity(kamerton_configuration::OptimizerStatePayloadIdentity);

impl PayloadIdentity {
    /// Constructs one positive exact member identity.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when the extent is zero or the digest is noncanonical.
    pub fn new(byte_count: u64, sha256: &str) -> Result<Self, OptimizerStateCodecError> {
        kamerton_configuration::OptimizerStatePayloadIdentity::new(byte_count, sha256)
            .map(Self)
            .map_err(map_shared_error)
    }

    /// Computes the exact identity of one nonempty member.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when the supplied member is empty or its extent is unrepresentable.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OptimizerStateCodecError> {
        kamerton_configuration::OptimizerStatePayloadIdentity::from_bytes(bytes)
            .map(Self)
            .map_err(map_shared_error)
    }

    /// Returns the exact positive member extent.
    #[must_use]
    pub const fn byte_count(&self) -> u64 {
        self.0.byte_count()
    }

    /// Returns the exact lowercase member SHA-256.
    #[must_use]
    pub fn sha256(&self) -> &str {
        self.0.sha256()
    }
}

/// Closed descriptor binding two exact payloads to their live authorities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateArtifact(kamerton_configuration::OptimizerStateArtifact);

impl OptimizerStateArtifact {
    /// Constructs one typed descriptor value.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when an outer digest is noncanonical.
    pub fn new(
        configuration_sha256: &str,
        optimizer_state_compatibility: OptimizerStateCompatibility,
        optimizer_variant: OptimizerVariant,
        parameter_generation_id: &str,
        state_tensorpack: PayloadIdentity,
        neuron_reset_generation_ledger: PayloadIdentity,
    ) -> Result<Self, OptimizerStateCodecError> {
        kamerton_configuration::OptimizerStateArtifact::new(
            configuration_sha256,
            optimizer_state_compatibility,
            optimizer_variant,
            parameter_generation_id,
            state_tensorpack.0,
            neuron_reset_generation_ledger.0,
        )
        .map(Self)
        .map_err(map_shared_error)
    }

    /// Returns the complete configuration identity.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        self.0.configuration_sha256()
    }

    /// Returns the authenticated closed continuation identity.
    #[must_use]
    pub const fn optimizer_state_compatibility(&self) -> &OptimizerStateCompatibility {
        self.0.optimizer_state_compatibility()
    }

    /// Returns the closed optimizer variant.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.0.optimizer_variant()
    }

    /// Returns the authenticated parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.0.parameter_generation_id()
    }

    /// Returns the exact state TensorPack identity.
    #[must_use]
    pub fn state_tensorpack(&self) -> PayloadIdentity {
        PayloadIdentity(self.0.state_tensorpack().clone())
    }

    /// Returns the exact neuron-reset-generation ledger identity.
    #[must_use]
    pub fn neuron_reset_generation_ledger(&self) -> PayloadIdentity {
        PayloadIdentity(self.0.neuron_reset_generation_ledger().clone())
    }
}

pub(super) fn encode_descriptor(
    artifact: &OptimizerStateArtifact,
) -> Result<Vec<u8>, OptimizerStateCodecError> {
    kamerton_configuration::encode_optimizer_state_artifact(&artifact.0).map_err(map_shared_error)
}

pub(super) fn decode_descriptor(
    bytes: &[u8],
    expected_byte_count: u64,
    expected_sha256: &str,
) -> Result<OptimizerStateArtifact, OptimizerStateCodecError> {
    kamerton_configuration::decode_optimizer_state_artifact(
        bytes,
        expected_byte_count,
        expected_sha256,
    )
    .map(OptimizerStateArtifact)
    .map_err(map_shared_error)
}

fn map_shared_error(
    error: kamerton_configuration::OptimizerStateArtifactError,
) -> OptimizerStateCodecError {
    use kamerton_configuration::OptimizerStateArtifactError as Shared;
    match error {
        Shared::InvalidDescriptor => OptimizerStateCodecError::InvalidDescriptor,
        error @ (Shared::InvalidConfigurationSha256 | Shared::InvalidParameterGenerationId) => {
            map_invalid_authority(matches!(error, Shared::InvalidParameterGenerationId))
        }
        Shared::InvalidDescriptorSha256 => OptimizerStateCodecError::InvalidDescriptorSha256,
        Shared::PayloadExtentOutOfBounds => OptimizerStateCodecError::PayloadExtentOutOfBounds,
        Shared::ResourceBudgetOverflow => OptimizerStateCodecError::ResourceBudgetOverflow,
        Shared::AllocationFailed => OptimizerStateCodecError::AllocationFailed,
        Shared::DescriptorByteCountMismatch { declared, actual } => {
            OptimizerStateCodecError::DescriptorByteCountMismatch { declared, actual }
        }
        Shared::DescriptorAuthenticationFailed => {
            OptimizerStateCodecError::DescriptorAuthenticationFailed
        }
        Shared::Configuration(error) => error.into(),
    }
}

// Generation authority belongs to state; configuration authority belongs to this descriptor.
fn map_invalid_authority(is_generation: bool) -> OptimizerStateCodecError {
    if is_generation {
        super::OptimizerStateError::InvalidParameterGenerationId.into()
    } else {
        OptimizerStateCodecError::InvalidConfigurationSha256
    }
}
