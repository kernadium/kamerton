//! Authentication and parsing of the closed optimizer-state outer descriptor.

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerStateArtifact as SharedOptimizerStateArtifact,
    OptimizerStateArtifactError, OptimizerStateCompatibility, OptimizerStatePayloadIdentity,
    OptimizerVariant, decode_optimizer_state_artifact, encode_optimizer_state_artifact,
};
use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};

use super::OptimizerStateLoadError;

#[cfg(test)]
#[path = "load_artifact/when_checkpoint_descriptor_is_admitted_tests.rs"]
mod when_checkpoint_descriptor_is_admitted_tests;

pub use kamerton_host_optimizer::resident::OptimizerStateLoadArtifacts;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PayloadIdentity(OptimizerStatePayloadIdentity);

impl PayloadIdentity {
    pub(super) fn new(byte_count: u64, sha256: &str) -> Result<Self, OptimizerStateLoadError> {
        OptimizerStatePayloadIdentity::new(byte_count, sha256)
            .map(Self)
            .map_err(|_| OptimizerStateLoadError::InvalidDescriptor)
    }

    pub(super) fn from_bytes(bytes: &[u8]) -> Result<Self, OptimizerStateLoadError> {
        if bytes.is_empty() {
            return Err(OptimizerStateLoadError::InvalidDescriptor);
        }
        let byte_count = u64::try_from(bytes.len())
            .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
        Self::new(byte_count, &sha256_hex(bytes))
    }

    pub(super) const fn byte_count(&self) -> u64 {
        self.0.byte_count()
    }

    pub(super) fn sha256(&self) -> &str {
        self.0.sha256()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct OptimizerStateArtifact(SharedOptimizerStateArtifact);

impl OptimizerStateArtifact {
    pub(super) fn new(
        configuration_sha256: &str,
        compatibility: OptimizerStateCompatibility,
        optimizer_variant: OptimizerVariant,
        parameter_generation_id: &str,
        ledger: PayloadIdentity,
        state: PayloadIdentity,
    ) -> Result<Self, OptimizerStateLoadError> {
        SharedOptimizerStateArtifact::new(
            configuration_sha256,
            compatibility,
            optimizer_variant,
            parameter_generation_id,
            state.0,
            ledger.0,
        )
        .map(Self)
        .map_err(map_artifact_error)
    }

    pub(super) const fn optimizer_variant(&self) -> OptimizerVariant {
        self.0.optimizer_variant()
    }

    pub(super) fn configuration_sha256(&self) -> &str {
        self.0.configuration_sha256()
    }

    pub(super) const fn compatibility(&self) -> &OptimizerStateCompatibility {
        self.0.optimizer_state_compatibility()
    }

    pub(super) fn require_generation(&self, expected: &str) -> Result<(), OptimizerStateLoadError> {
        if !sha256_hex_eq_constant_time(expected, self.0.parameter_generation_id()) {
            return Err(OptimizerStateLoadError::ParameterGenerationMismatch);
        }
        Ok(())
    }

    pub(super) fn ledger(&self) -> PayloadIdentity {
        PayloadIdentity(self.0.neuron_reset_generation_ledger().clone())
    }

    pub(super) fn state(&self) -> PayloadIdentity {
        PayloadIdentity(self.0.state_tensorpack().clone())
    }
}

pub(super) fn encode_artifact(
    artifact: &OptimizerStateArtifact,
) -> Result<Vec<u8>, OptimizerStateLoadError> {
    encode_optimizer_state_artifact(&artifact.0).map_err(map_artifact_error)
}

pub(super) fn authenticate_artifact(
    configuration: &AdmittedConfiguration,
    artifacts: OptimizerStateLoadArtifacts<'_>,
) -> Result<OptimizerStateArtifact, OptimizerStateLoadError> {
    authenticate_descriptor_bytes(
        configuration,
        (
            artifacts.descriptor_bytes(),
            artifacts.descriptor_byte_count(),
            artifacts.descriptor_sha256(),
        ),
    )
}

/// Validates the descriptor alone for read-only consumers; it grants no ledger or load authority.
pub(super) fn authenticate_descriptor_bytes(
    configuration: &AdmittedConfiguration,
    descriptor: (&[u8], u64, &str),
) -> Result<OptimizerStateArtifact, OptimizerStateLoadError> {
    let artifact = decode_descriptor(descriptor)?;
    configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?;
    let target = OptimizerStateCompatibility::derive(configuration)?;
    if let Some(field) = artifact.compatibility().first_mismatch(&target) {
        return Err(OptimizerStateLoadError::CompatibilityMismatch(field));
    }
    Ok(artifact)
}

fn decode_descriptor(
    (bytes, byte_count, sha256): (&[u8], u64, &str),
) -> Result<OptimizerStateArtifact, OptimizerStateLoadError> {
    decode_optimizer_state_artifact(bytes, byte_count, sha256)
        .map(OptimizerStateArtifact)
        .map_err(map_artifact_error)
}

pub(super) fn require_member_extents(
    artifact: &OptimizerStateArtifact,
    artifacts: OptimizerStateLoadArtifacts<'_>,
) -> Result<(), OptimizerStateLoadError> {
    require_member_extent(
        "state TensorPack",
        artifact.state().byte_count(),
        artifacts.state_tensorpack_bytes(),
    )?;
    require_member_extent(
        "neuron reset ledger",
        artifact.ledger().byte_count(),
        artifacts.neuron_reset_ledger_bytes(),
    )?;
    Ok(())
}

fn require_member_extent(
    role: &'static str,
    declared: u64,
    bytes: &[u8],
) -> Result<(), OptimizerStateLoadError> {
    let actual =
        u64::try_from(bytes.len()).map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    if actual == declared {
        Ok(())
    } else {
        Err(OptimizerStateLoadError::MemberByteCountMismatch {
            role,
            declared,
            actual,
        })
    }
}

fn map_artifact_error(error: OptimizerStateArtifactError) -> OptimizerStateLoadError {
    match error {
        OptimizerStateArtifactError::PayloadExtentOutOfBounds => {
            OptimizerStateLoadError::DescriptorExtentOutOfBounds
        }
        OptimizerStateArtifactError::InvalidDescriptorSha256 => {
            OptimizerStateLoadError::InvalidDescriptorSha256
        }
        OptimizerStateArtifactError::DescriptorByteCountMismatch { declared, actual } => {
            OptimizerStateLoadError::DescriptorByteCountMismatch { declared, actual }
        }
        OptimizerStateArtifactError::DescriptorAuthenticationFailed => {
            OptimizerStateLoadError::DescriptorAuthenticationFailed
        }
        OptimizerStateArtifactError::InvalidDescriptor
        | OptimizerStateArtifactError::InvalidConfigurationSha256
        | OptimizerStateArtifactError::InvalidParameterGenerationId => {
            OptimizerStateLoadError::InvalidDescriptor
        }
        OptimizerStateArtifactError::Configuration(error) => error.into(),
        OptimizerStateArtifactError::ResourceBudgetOverflow => {
            OptimizerStateLoadError::ResourceBudgetOverflow
        }
        OptimizerStateArtifactError::AllocationFailed => OptimizerStateLoadError::AllocationFailed,
    }
}
