//! Ordinary non-golden initialization lineage and exact model/root authentication.

use kamerton_contracts::v1::{ArtifactReference, ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

use super::{
    AuthenticatedInitializationInput, ConfigurationError, ModelConfiguration, model_sha256,
};

/// Current non-golden ordinary initialization contract identity.
pub const INITIALIZATION_CONTRACT_ID: &str = "kamerton:initialization:1.0";

/// Immutable ordinary initialization record, distinct from generator-owned evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InitializationRecord {
    pub(super) model_sha256: String,
    pub(super) parameter_seed: u64,
    pub(super) parameter_tensorpack: ArtifactReference,
    pub(super) parameter_generation_id: String,
    pub(super) initial_state_tensorpack: Option<ArtifactReference>,
}

impl InitializationRecord {
    /// Binds explicit initialized bytes to an authenticated seed and model identity.
    pub fn create(
        model: &ModelConfiguration,
        initialization_input: &AuthenticatedInitializationInput,
        parameter_tensorpack: ArtifactReference,
        parameter_generation_id: &str,
        initial_state_tensorpack: Option<ArtifactReference>,
    ) -> Result<Self, ConfigurationError> {
        validate_reference(&parameter_tensorpack, "initial_parameters")?;
        if let Some(reference) = &initial_state_tensorpack {
            validate_reference(reference, "initial_optimizer_state_tensorpack")?;
        }
        require_sha256(parameter_generation_id)?;
        Ok(Self {
            model_sha256: model_sha256(model)?,
            parameter_seed: initialization_input.parameter_seed(),
            parameter_tensorpack,
            parameter_generation_id: parameter_generation_id.to_owned(),
            initial_state_tensorpack,
        })
    }

    /// Authenticates exact retained bytes, current closed fields, and the admitted model.
    pub fn admit(
        bytes: &[u8],
        expected_byte_count: u64,
        expected_sha256: &str,
        model: &ModelConfiguration,
    ) -> Result<Self, ConfigurationError> {
        require_sha256(expected_sha256)?;
        if bytes.len() as u64 != expected_byte_count
            || !sha256_hex_eq_constant_time(&sha256_hex(bytes), expected_sha256)
        {
            return Err(ConfigurationError::Authentication(
                "initialization record identity differs",
            ));
        }
        let record = super::initialization_record_codec::decode(bytes)?;
        if record.serialize()? != bytes || record.model_sha256 != model_sha256(model)? {
            return Err(ConfigurationError::Semantic(
                "initialization record model or canonical bytes differ",
            ));
        }
        Ok(record)
    }

    /// Checks the saved training ledger root without comparing historical bytes to trained state.
    pub fn require_training_lineage(
        &self,
        model: &ModelConfiguration,
        root: &str,
    ) -> Result<(), ConfigurationError> {
        if self.initial_state_tensorpack.is_none()
            || self.model_sha256 != model_sha256(model)?
            || !sha256_hex_eq_constant_time(&self.sha256()?, root)
        {
            return Err(ConfigurationError::Authentication(
                "initialization record does not bind model and training ledger root",
            ));
        }
        Ok(())
    }

    /// Returns the unchanged seed of the source initialization lineage.
    pub const fn parameter_seed(&self) -> u64 {
        self.parameter_seed
    }

    /// Returns the initialized parameter TensorPack reference, not a current trained generation.
    pub const fn parameter_tensorpack(&self) -> &ArtifactReference {
        &self.parameter_tensorpack
    }

    /// Returns the original parameter-generation identity.
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    /// Returns the optional original optimizer-state TensorPack reference.
    pub const fn initial_state_tensorpack(&self) -> Option<&ArtifactReference> {
        self.initial_state_tensorpack.as_ref()
    }

    /// Returns the exact ten-field current ordinary record bytes and uniform semantic maps.
    pub fn serialize(&self) -> Result<Vec<u8>, ConfigurationError> {
        let versions = kamerton_contracts::v1::consumed_versions::for_record(
            kamerton_contracts::v1::consumed_versions::RecordMeaning::Initialization,
        )
        .map_err(|_| ConfigurationError::Semantic("initialization meanings are unavailable"))?;
        let initializer = kamerton_contracts::v1::consumed_versions::spec_identity(
            "initialization",
        )
        .map_err(|_| ConfigurationError::Semantic("initialization meaning is unavailable"))?;
        let state = self
            .initial_state_tensorpack
            .as_ref()
            .map(reference_value)
            .unwrap_or(ProtocolJsonValue::Null);
        let document = object(vec![
            ("contract_id", string(INITIALIZATION_CONTRACT_ID)),
            ("file_format_versions", versions.formats),
            ("initial_state_tensorpack_or_null", state),
            ("initializer_algorithm_id", string(initializer)),
            ("model_sha256", string(&self.model_sha256)),
            (
                "parameter_generation_id",
                string(&self.parameter_generation_id),
            ),
            (
                "parameter_seed",
                string(&format!("0x{:016x}", self.parameter_seed)),
            ),
            (
                "parameter_tensorpack",
                reference_value(&self.parameter_tensorpack),
            ),
            ("protocol_versions", versions.protocol),
            ("spec_versions", versions.spec),
        ]);
        canonicalize_protocol_json(&document).map_err(|_| {
            ConfigurationError::Syntax("initialization record is outside canonical JSON")
        })
    }

    /// Returns the root identity retained by every descendant training ledger.
    pub fn sha256(&self) -> Result<String, ConfigurationError> {
        self.serialize().map(|bytes| sha256_hex(&bytes))
    }
}

fn reference_value(reference: &ArtifactReference) -> ProtocolJsonValue {
    object(vec![
        ("byte_count", string(reference.byte_count())),
        ("contract_id", string(reference.contract_id())),
        ("media_type", string(reference.media_type())),
        ("name", string(reference.name())),
        ("path", string(reference.path())),
        ("sha256", string(reference.sha256())),
    ])
}

fn object(fields: Vec<(&str, ProtocolJsonValue)>) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        fields
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect(),
    )
}

fn string(value: &str) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.into())
}

pub(super) fn require_sha256(value: &str) -> Result<(), ConfigurationError> {
    if !is_lowercase_sha256_hex(value) {
        return Err(ConfigurationError::Semantic(
            "initialization record digest is not canonical",
        ));
    }
    Ok(())
}

pub(super) fn validate_reference(
    reference: &ArtifactReference,
    name: &str,
) -> Result<(), ConfigurationError> {
    let count = reference.byte_count();
    let path = reference.path();
    if reference.name() != name
        || reference.contract_id() != "kamerton:tensorpack:1.0"
        || reference.media_type() != "application/vnd.kamerton.tensorpack.v1"
        || count.starts_with('0')
        || count.is_empty()
        || !count.bytes().all(|byte| byte.is_ascii_digit())
        || count.parse::<u64>().is_err()
        || path.contains('\0')
        || path.split('/').any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(ConfigurationError::Semantic(
            "initialization TensorPack reference is invalid",
        ));
    }
    require_sha256(reference.sha256())
}
