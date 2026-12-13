//! Authentication-first admission of immutable configuration values.

use super::parser::{parse_configuration_document, parse_configuration_values};
use super::serialization::serialize_configuration;
use super::{
    ConfigurationError, ConfigurationRecord, ExecutionConfiguration, ExecutionConfigurationValues,
    ModelConfiguration, ModelConfigurationValues, NumericDataType, OptimizerConfiguration,
    OptimizerVariant, WorkloadConfiguration,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

/// Computes the lowercase SHA-256 identity of exact configuration bytes.
pub fn configuration_sha256(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

/// One opaque immutable candidate produced only by [`parse_configuration`].
///
/// The authenticated bytes and their containing-boundary identity remain private. Callers may
/// retain the candidate only long enough to pass it to [`validate_configuration`].
pub struct ParsedConfiguration {
    canonical_bytes: Vec<u8>,
    expected_byte_count: u64,
    configuration_sha256: String,
}

/// Authenticates and strictly parses one exact canonical configuration document.
///
/// This operation checks the containing byte count and lowercase SHA-256 before examining the
/// document. It establishes strict UTF-8/RFC 8785 syntax and current-contract dispatch without
/// applying the closed schema or materializing semantic configuration values.
///
/// # Errors
///
/// Returns [`ConfigurationError::Authentication`] for a false containing identity,
/// [`ConfigurationError::Syntax`] for noncanonical bytes, or
/// [`ConfigurationError::Semantic`] for a rejected current contract identity or a numeric value
/// outside the exact representable canonical domain.
pub fn parse_configuration(
    bytes: &[u8],
    expected_byte_count: u64,
    expected_sha256: &str,
) -> Result<ParsedConfiguration, ConfigurationError> {
    let observed_sha256 = authenticate_configuration(bytes, expected_byte_count, expected_sha256)?;
    let canonical_bytes = bytes.to_vec();
    parse_configuration_document(&canonical_bytes)?;
    Ok(ParsedConfiguration {
        canonical_bytes,
        expected_byte_count,
        configuration_sha256: observed_sha256,
    })
}

/// Validates one opaque parsed candidate into authenticated immutable configuration values.
///
/// The authenticated bytes are checked again before semantic materialization, and the resulting
/// values must reproduce those exact bytes.
///
/// # Errors
///
/// Returns the same typed authentication, syntax, or semantic refusal that independent complete
/// admission would return.
pub fn validate_configuration(
    parsed_configuration: ParsedConfiguration,
) -> Result<AdmittedConfiguration, ConfigurationError> {
    authenticate_configuration(
        &parsed_configuration.canonical_bytes,
        parsed_configuration.expected_byte_count,
        &parsed_configuration.configuration_sha256,
    )?;
    let record = parse_configuration_values(&parsed_configuration.canonical_bytes)?.validate()?;
    if serialize_configuration(&record)? != parsed_configuration.canonical_bytes {
        return Err(ConfigurationError::Syntax(
            "typed values do not reproduce authenticated bytes",
        ));
    }
    Ok(AdmittedConfiguration {
        record,
        canonical_bytes: parsed_configuration.canonical_bytes,
        configuration_sha256: parsed_configuration.configuration_sha256,
    })
}

/// Authenticated configuration whose value and exact bytes remain bound together.
#[derive(Debug)]
pub struct AdmittedConfiguration {
    record: ConfigurationRecord,
    canonical_bytes: Vec<u8>,
    configuration_sha256: String,
}

impl AdmittedConfiguration {
    /// Authenticates exact bytes before parsing and validates their closed typed record.
    pub fn admit(
        bytes: &[u8],
        expected_byte_count: u64,
        expected_sha256: &str,
    ) -> Result<Self, ConfigurationError> {
        let parsed_configuration =
            parse_configuration(bytes, expected_byte_count, expected_sha256)?;
        validate_configuration(parsed_configuration)
    }

    /// Returns the authenticated byte count.
    pub fn byte_count(&self) -> u64 {
        self.canonical_bytes.len() as u64
    }

    /// Returns the authenticated lowercase SHA-256 identity.
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the validated model configuration.
    pub const fn model_configuration(&self) -> &ModelConfiguration {
        self.record.model_configuration()
    }

    /// Returns the optional per-request workload without inventing a batch.
    pub const fn workload_configuration(&self) -> Option<&WorkloadConfiguration> {
        self.record.workload_configuration()
    }

    /// Returns the optional validated optimizer configuration.
    pub const fn optimizer_configuration(&self) -> Option<&OptimizerConfiguration> {
        self.record.optimizer_configuration()
    }

    /// Returns the validated engine-neutral execution configuration.
    pub const fn execution_configuration(&self) -> &ExecutionConfiguration {
        self.record.execution_configuration()
    }

    /// Recreates exact canonical bytes from the immutable typed value.
    pub fn serialize(&self) -> Result<Vec<u8>, ConfigurationError> {
        let serialized = serialize_configuration(&self.record)?;
        if serialized != self.canonical_bytes {
            return Err(ConfigurationError::Syntax(
                "typed values no longer reproduce authenticated bytes",
            ));
        }
        Ok(serialized)
    }
}

pub(super) struct ParsedConfigurationValues {
    pub(super) execution: ParsedExecutionConfigurationValues,
    pub(super) model: ParsedModelConfigurationValues,
    pub(super) optimizer: ParsedOptimizerConfigurationValues,
    pub(super) workload: Option<WorkloadConfiguration>,
}

impl ParsedConfigurationValues {
    pub(super) fn validate(self) -> Result<ConfigurationRecord, ConfigurationError> {
        let execution = self.execution.validate()?;
        let model = self.model.validate()?;
        let optimizer = self.optimizer.validate()?;
        Ok(ConfigurationRecord::new(
            model,
            optimizer,
            execution,
            self.workload,
        ))
    }
}

pub(super) struct ParsedExecutionConfigurationValues {
    pub(super) engine_id: String,
    pub(super) backend_id: String,
    pub(super) provider_id: String,
    pub(super) configuration_id: String,
    pub(super) target_id: String,
    pub(super) device_id: String,
    pub(super) master_data_type: String,
    pub(super) compute_data_type: String,
    pub(super) accumulation_data_type: String,
    pub(super) storage_data_type: String,
    pub(super) materialization_permission: String,
}

impl ParsedExecutionConfigurationValues {
    fn validate(self) -> Result<ExecutionConfiguration, ConfigurationError> {
        let accumulation_data_type = NumericDataType::parse(&self.accumulation_data_type)?;
        let compute_data_type = NumericDataType::parse(&self.compute_data_type)?;
        let master_data_type = NumericDataType::parse(&self.master_data_type)?;
        let storage_data_type = NumericDataType::parse(&self.storage_data_type)?;
        ExecutionConfiguration::new(ExecutionConfigurationValues {
            engine_id: self.engine_id,
            backend_id: self.backend_id,
            provider_id: self.provider_id,
            configuration_id: self.configuration_id,
            target_id: self.target_id,
            device_id: self.device_id,
            master_data_type,
            compute_data_type,
            accumulation_data_type,
            storage_data_type,
            materialization_permission: self.materialization_permission,
        })
    }
}

pub(super) struct ParsedModelConfigurationValues {
    pub(super) input_width: i64,
    pub(super) model_width: i64,
    pub(super) intermediate_width: i64,
    pub(super) block_count: i64,
    pub(super) output_width: i64,
    pub(super) output_bias: bool,
    pub(super) rms_epsilon: f64,
}

impl ParsedModelConfigurationValues {
    fn validate(self) -> Result<ModelConfiguration, ConfigurationError> {
        let block_count = checked_dimension(self.block_count)?;
        let input_width = checked_dimension(self.input_width)?;
        let intermediate_width = checked_dimension(self.intermediate_width)?;
        let model_width = checked_dimension(self.model_width)?;
        let output_width = checked_dimension(self.output_width)?;
        ModelConfiguration::new(ModelConfigurationValues {
            input_width,
            model_width,
            intermediate_width,
            block_count,
            output_width,
            output_bias: self.output_bias,
            rms_epsilon: self.rms_epsilon,
        })
    }
}

pub(super) enum ParsedOptimizerConfigurationValues {
    /// NAMESPACE-001 graph-only branch: `"optimizer_configuration":null`.
    GraphOnly,
    Training {
        beta_one: f64,
        beta_two: f64,
        learning_rate: f64,
        optimizer_epsilon: f64,
        optimizer_variant: String,
        weight_decay: f64,
    },
}

impl ParsedOptimizerConfigurationValues {
    fn validate(self) -> Result<Option<OptimizerConfiguration>, ConfigurationError> {
        match self {
            Self::GraphOnly => Ok(None),
            Self::Training {
                beta_one,
                beta_two,
                learning_rate,
                optimizer_epsilon,
                optimizer_variant,
                weight_decay,
            } => {
                let variant = OptimizerVariant::parse(&optimizer_variant)?;
                OptimizerConfiguration::new(
                    variant,
                    learning_rate,
                    beta_one,
                    beta_two,
                    optimizer_epsilon,
                    weight_decay,
                )
                .map(Some)
            }
        }
    }
}

pub(super) fn parse_parameter_seed(value: &str) -> Result<u64, ConfigurationError> {
    let Some(digits) = value.strip_prefix("0x") else {
        return Err(seed_error());
    };
    if digits.len() != 16
        || !digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(seed_error());
    }
    u64::from_str_radix(digits, 16).map_err(|_| seed_error())
}

pub(super) fn checked_dimension(value: i64) -> Result<i32, ConfigurationError> {
    i32::try_from(value).map_err(|_| dimension_range_error())
}

const fn seed_error() -> ConfigurationError {
    ConfigurationError::Semantic("parameter_seed must be 0x plus 16 lowercase hex digits")
}

const fn dimension_range_error() -> ConfigurationError {
    ConfigurationError::Semantic("configuration dimension is outside signed 32-bit range")
}

fn authenticate_configuration(
    bytes: &[u8],
    expected_byte_count: u64,
    expected_sha256: &str,
) -> Result<String, ConfigurationError> {
    if !is_lowercase_sha256_hex(expected_sha256) {
        return Err(ConfigurationError::Authentication(
            "expected digest must be lowercase SHA-256",
        ));
    }
    let byte_count = u64::try_from(bytes.len()).map_err(|_| {
        ConfigurationError::Authentication("configuration byte count is unrepresentable")
    })?;
    if byte_count != expected_byte_count {
        return Err(ConfigurationError::Authentication(
            "configuration byte count mismatch",
        ));
    }
    let observed_sha256 = configuration_sha256(bytes);
    if !sha256_hex_eq_constant_time(&observed_sha256, expected_sha256) {
        return Err(ConfigurationError::Authentication(
            "configuration SHA-256 mismatch",
        ));
    }
    Ok(observed_sha256)
}
