//! Closed outer descriptor for one authenticated optimizer-state snapshot.

use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

use crate::{OptimizerStateCompatibility, OptimizerVariant};

mod error;
pub use error::OptimizerStateArtifactError;
use kamerton_contracts::v1::OptimizerStateWireCursor;

/// OPT-STATE-001 exact maximum of the closed descriptor with compatibility projection.
pub const MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT: u64 = 1404;
const CONTRACT_ID: &str = "kamerton:optimizer_state:1.0";

/// Exact identity of one nonempty contained optimizer-state member.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStatePayloadIdentity {
    byte_count: u64,
    sha256: String,
}

impl OptimizerStatePayloadIdentity {
    /// Constructs one positive exact member identity.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when the extent is zero or the digest is noncanonical.
    pub fn new(byte_count: u64, sha256: &str) -> Result<Self, OptimizerStateArtifactError> {
        if byte_count == 0 || !is_lowercase_sha256_hex(sha256) {
            return Err(OptimizerStateArtifactError::InvalidDescriptor);
        }
        Ok(Self {
            byte_count,
            sha256: copy_string(sha256)?,
        })
    }

    /// Computes the exact identity of one nonempty member.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when the supplied member is empty or its extent is unrepresentable.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OptimizerStateArtifactError> {
        if bytes.is_empty() {
            return Err(OptimizerStateArtifactError::PayloadExtentOutOfBounds);
        }
        Self::new(
            u64::try_from(bytes.len())
                .map_err(|_| OptimizerStateArtifactError::ResourceBudgetOverflow)?,
            &sha256_hex(bytes),
        )
    }

    /// Returns the exact positive member extent.
    #[must_use]
    pub const fn byte_count(&self) -> u64 {
        self.byte_count
    }

    /// Returns the exact lowercase member SHA-256.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// Closed descriptor binding two exact payloads to their live authorities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateArtifact {
    configuration_sha256: String,
    optimizer_state_compatibility: OptimizerStateCompatibility,
    optimizer_variant: OptimizerVariant,
    parameter_generation_id: String,
    neuron_reset_generation_ledger: OptimizerStatePayloadIdentity,
    state_tensorpack: OptimizerStatePayloadIdentity,
}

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
        state_tensorpack: OptimizerStatePayloadIdentity,
        neuron_reset_generation_ledger: OptimizerStatePayloadIdentity,
    ) -> Result<Self, OptimizerStateArtifactError> {
        if !is_lowercase_sha256_hex(configuration_sha256) {
            return Err(OptimizerStateArtifactError::InvalidConfigurationSha256);
        }
        if !is_lowercase_sha256_hex(parameter_generation_id) {
            return Err(OptimizerStateArtifactError::InvalidParameterGenerationId);
        }
        if optimizer_state_compatibility.optimizer_variant() != optimizer_variant {
            return Err(OptimizerStateArtifactError::InvalidDescriptor);
        }
        Ok(Self {
            configuration_sha256: copy_string(configuration_sha256)?,
            optimizer_state_compatibility,
            optimizer_variant,
            parameter_generation_id: copy_string(parameter_generation_id)?,
            neuron_reset_generation_ledger,
            state_tensorpack,
        })
    }

    /// Returns the complete configuration identity.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the authenticated closed continuation identity.
    #[must_use]
    pub const fn optimizer_state_compatibility(&self) -> &OptimizerStateCompatibility {
        &self.optimizer_state_compatibility
    }

    /// Returns the closed optimizer variant.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Returns the authenticated parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the exact state TensorPack identity.
    #[must_use]
    pub const fn state_tensorpack(&self) -> &OptimizerStatePayloadIdentity {
        &self.state_tensorpack
    }

    /// Returns the exact neuron-reset-generation ledger identity.
    #[must_use]
    pub const fn neuron_reset_generation_ledger(&self) -> &OptimizerStatePayloadIdentity {
        &self.neuron_reset_generation_ledger
    }
}

impl OptimizerStateArtifact {
    /// Encodes borrowed descriptor fields without cloning payload identities or outer strings.
    ///
    /// Engine-owned DTO facades supply their already admitted representation fields.
    ///
    /// # Errors
    /// Refuses compatibility encoding, unrepresentable extent or complete private allocation.
    pub fn encode_projection(
        configuration_sha256: &str,
        compatibility: &OptimizerStateCompatibility,
        variant: OptimizerVariant,
        parameter_generation_id: &str,
        state: (u64, &str),
        ledger: (u64, &str),
    ) -> Result<Vec<u8>, OptimizerStateArtifactError> {
        let capacity = usize::try_from(MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT)
            .map_err(|_| OptimizerStateArtifactError::ResourceBudgetOverflow)?;
        let mut bytes = bounded_bytes(capacity)?;
        append(&mut bytes, b"{\"configuration_sha256\":\"");
        append(&mut bytes, configuration_sha256.as_bytes());
        append(&mut bytes, b"\",\"contract_id\":\"");
        append(&mut bytes, CONTRACT_ID.as_bytes());
        append(&mut bytes, b"\",\"neuron_reset_generation_ledger\":");
        append_payload_identity(&mut bytes, ledger);
        append(&mut bytes, b",\"optimizer_state_compatibility\":");
        append(&mut bytes, &compatibility.serialize()?);
        append(&mut bytes, b",\"optimizer_state_compatibility_sha256\":\"");
        append(&mut bytes, compatibility.sha256()?.as_bytes());
        append(&mut bytes, b"\",\"optimizer_variant\":\"");
        append(&mut bytes, variant.identifier().as_bytes());
        append(&mut bytes, b"\",\"parameter_generation_id\":\"");
        append(&mut bytes, parameter_generation_id.as_bytes());
        append(&mut bytes, b"\",\"state_tensorpack\":");
        append_payload_identity(&mut bytes, state);
        append(&mut bytes, b"}");
        if u64::try_from(bytes.len())
            .map_err(|_| OptimizerStateArtifactError::ResourceBudgetOverflow)?
            > MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT
        {
            return Err(OptimizerStateArtifactError::PayloadExtentOutOfBounds);
        }
        Ok(bytes)
    }

    /// Moves validated descriptor fields into a consumer DTO without cloning storage.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        String,
        OptimizerStateCompatibility,
        OptimizerVariant,
        String,
        OptimizerStatePayloadIdentity,
        OptimizerStatePayloadIdentity,
    ) {
        (
            self.configuration_sha256,
            self.optimizer_state_compatibility,
            self.optimizer_variant,
            self.parameter_generation_id,
            self.state_tensorpack,
            self.neuron_reset_generation_ledger,
        )
    }
}

/// Encodes the closed OPT-STATE-001 descriptor with its authenticated compatibility projection.
pub fn encode_optimizer_state_artifact(
    artifact: &OptimizerStateArtifact,
) -> Result<Vec<u8>, OptimizerStateArtifactError> {
    OptimizerStateArtifact::encode_projection(
        artifact.configuration_sha256(),
        artifact.optimizer_state_compatibility(),
        artifact.optimizer_variant(),
        artifact.parameter_generation_id(),
        (
            artifact.state_tensorpack().byte_count(),
            artifact.state_tensorpack().sha256(),
        ),
        (
            artifact.neuron_reset_generation_ledger().byte_count(),
            artifact.neuron_reset_generation_ledger().sha256(),
        ),
    )
}

/// Authenticates the exact persisted descriptor identity and closed OPT-STATE-001 representation.
pub fn decode_optimizer_state_artifact(
    bytes: &[u8],
    expected_byte_count: u64,
    expected_sha256: &str,
) -> Result<OptimizerStateArtifact, OptimizerStateArtifactError> {
    authenticate_descriptor(bytes, expected_byte_count, expected_sha256)?;
    let artifact = parse_descriptor(bytes)?;
    if encode_optimizer_state_artifact(&artifact)? != bytes {
        return Err(OptimizerStateArtifactError::InvalidDescriptor);
    }
    Ok(artifact)
}

fn authenticate_descriptor(
    bytes: &[u8],
    expected_byte_count: u64,
    expected_sha256: &str,
) -> Result<(), OptimizerStateArtifactError> {
    if expected_byte_count == 0 || expected_byte_count > MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT
    {
        return Err(OptimizerStateArtifactError::PayloadExtentOutOfBounds);
    }
    if !is_lowercase_sha256_hex(expected_sha256) {
        return Err(OptimizerStateArtifactError::InvalidDescriptorSha256);
    }
    let actual = u64::try_from(bytes.len())
        .map_err(|_| OptimizerStateArtifactError::ResourceBudgetOverflow)?;
    if actual != expected_byte_count {
        return Err(OptimizerStateArtifactError::DescriptorByteCountMismatch {
            declared: expected_byte_count,
            actual,
        });
    }
    if !sha256_hex_eq_constant_time(&sha256_hex(bytes), expected_sha256) {
        return Err(OptimizerStateArtifactError::DescriptorAuthenticationFailed);
    }
    Ok(())
}

fn parse_descriptor(bytes: &[u8]) -> Result<OptimizerStateArtifact, OptimizerStateArtifactError> {
    let mut cursor = OptimizerStateWireCursor::new(bytes)?;
    cursor.expect(b"{\"configuration_sha256\":")?;
    let configuration_sha256 = cursor.read_sha256()?;
    cursor.expect(b",\"contract_id\":")?;
    if cursor.read_ascii_string()? != CONTRACT_ID {
        return Err(OptimizerStateArtifactError::InvalidDescriptor);
    }
    cursor.expect(b",\"neuron_reset_generation_ledger\":")?;
    let ledger = parse_payload_identity(&mut cursor)?;
    cursor.expect(b",\"optimizer_state_compatibility\":")?;
    let compatibility = OptimizerStateCompatibility::parse(cursor.read_flat_object()?)
        .map_err(|_| OptimizerStateArtifactError::InvalidDescriptor)?;
    cursor.expect(b",\"optimizer_state_compatibility_sha256\":")?;
    if !sha256_hex_eq_constant_time(&compatibility.sha256()?, cursor.read_sha256()?) {
        return Err(OptimizerStateArtifactError::InvalidDescriptor);
    }
    cursor.expect(b",\"optimizer_variant\":")?;
    let optimizer_variant = parse_variant(cursor.read_ascii_string()?)?;
    cursor.expect(b",\"parameter_generation_id\":")?;
    let parameter_generation_id = cursor.read_sha256()?;
    cursor.expect(b",\"state_tensorpack\":")?;
    let state = parse_payload_identity(&mut cursor)?;
    cursor.expect(b"}")?;
    cursor.finish()?;
    OptimizerStateArtifact::new(
        configuration_sha256,
        compatibility,
        optimizer_variant,
        parameter_generation_id,
        state,
        ledger,
    )
    .map_err(map_descriptor_error)
}

fn parse_payload_identity(
    cursor: &mut OptimizerStateWireCursor<'_>,
) -> Result<OptimizerStatePayloadIdentity, OptimizerStateArtifactError> {
    cursor.expect(b"{\"byte_count\":")?;
    let byte_count = cursor.read_quoted_u64(u64::MAX, true)?;
    cursor.expect(b",\"sha256\":")?;
    let sha256 = cursor.read_sha256()?;
    cursor.expect(b"}")?;
    OptimizerStatePayloadIdentity::new(byte_count, sha256).map_err(map_descriptor_error)
}

fn parse_variant(value: &str) -> Result<OptimizerVariant, OptimizerStateArtifactError> {
    match value {
        "adamw32" => Ok(OptimizerVariant::AdamW32),
        "hybrid_blockwise_adamw8bit" => Ok(OptimizerVariant::HybridBlockwiseAdamW8Bit),
        _ => Err(OptimizerStateArtifactError::InvalidDescriptor),
    }
}

fn append_payload_identity(bytes: &mut Vec<u8>, identity: (u64, &str)) {
    append(bytes, b"{\"byte_count\":\"");
    append_decimal(bytes, identity.0);
    append(bytes, b"\",\"sha256\":\"");
    append(bytes, identity.1.as_bytes());
    append(bytes, b"\"}");
}

pub(super) use kamerton_contracts::v1::append_unsigned_decimal as append_decimal;

pub(super) fn bounded_bytes(capacity: usize) -> Result<Vec<u8>, OptimizerStateArtifactError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| OptimizerStateArtifactError::AllocationFailed)?;
    Ok(bytes)
}

pub(super) fn append(target: &mut Vec<u8>, value: &[u8]) {
    target.extend_from_slice(value);
}

fn copy_string(value: &str) -> Result<String, OptimizerStateArtifactError> {
    let mut copied = String::new();
    copied
        .try_reserve_exact(value.len())
        .map_err(|_| OptimizerStateArtifactError::AllocationFailed)?;
    copied.push_str(value);
    Ok(copied)
}

fn map_descriptor_error(error: OptimizerStateArtifactError) -> OptimizerStateArtifactError {
    match error {
        OptimizerStateArtifactError::AllocationFailed => error,
        _ => OptimizerStateArtifactError::InvalidDescriptor,
    }
}
