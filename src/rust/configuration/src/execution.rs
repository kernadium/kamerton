//! Engine-neutral NAMESPACE-001 execution configuration values.

use super::ConfigurationError;

/// Closed numeric data types admitted by NUMERICS-001.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericDataType {
    /// IEEE binary16.
    Float16,
    /// Brain floating point binary16.
    Bfloat16,
    /// IEEE binary32.
    Float32,
    /// IEEE binary64.
    Float64,
}

impl NumericDataType {
    pub(super) const fn identifier(self) -> &'static str {
        match self {
            Self::Float16 => "fp16",
            Self::Bfloat16 => "bf16",
            Self::Float32 => "fp32",
            Self::Float64 => "fp64",
        }
    }

    pub(super) fn parse(value: &str) -> Result<Self, ConfigurationError> {
        match value {
            "fp16" => Ok(Self::Float16),
            "bf16" => Ok(Self::Bfloat16),
            "fp32" => Ok(Self::Float32),
            "fp64" => Ok(Self::Float64),
            _ => Err(ConfigurationError::Semantic(
                "execution data type is outside the closed registry",
            )),
        }
    }
}

/// Candidate fields used to construct one engine-neutral execution identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionConfigurationValues {
    /// Engine identity.
    pub engine_id: String,
    /// Backend identity.
    pub backend_id: String,
    /// Provider identity.
    pub provider_id: String,
    /// Configuration identity.
    pub configuration_id: String,
    /// Target identity.
    pub target_id: String,
    /// Device identity.
    pub device_id: String,
    /// Master parameter data type.
    pub master_data_type: NumericDataType,
    /// Compute data type.
    pub compute_data_type: NumericDataType,
    /// Accumulation data type.
    pub accumulation_data_type: NumericDataType,
    /// Storage data type.
    pub storage_data_type: NumericDataType,
    /// Materialization permission identity.
    pub materialization_permission: String,
}

/// Validated immutable engine-neutral execution identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionConfiguration {
    values: ExecutionConfigurationValues,
}

impl ExecutionConfiguration {
    /// Projects the same closed immutable execution fields into the ordinary protocol DTO.
    /// No engine, route, numeric type, or materialization permission is selected here.
    #[must_use]
    pub fn to_protocol_execution(&self) -> kamerton_contracts::v1::ExecutionConfiguration {
        use kamerton_contracts::v1::{ExecutionConfiguration, ExecutionConfigurationValues};
        ExecutionConfiguration::new(ExecutionConfigurationValues {
            engine_id: self.engine_id().into(),
            backend_id: self.backend_id().into(),
            provider_id: self.provider_id().into(),
            configuration_id: self.configuration_id().into(),
            target_id: self.target_id().into(),
            device_id: self.device_id().into(),
            master_dtype: self.master_data_type().identifier().into(),
            compute_dtype: self.compute_data_type().identifier().into(),
            accumulation_dtype: self.accumulation_data_type().identifier().into(),
            storage_dtype: self.storage_data_type().identifier().into(),
            materialization_permission: self.materialization_permission().into(),
        })
    }

    /// Validates identifiers and the closed cross-field data-type law.
    pub fn new(values: ExecutionConfigurationValues) -> Result<Self, ConfigurationError> {
        for identifier in [
            values.engine_id.as_str(),
            values.backend_id.as_str(),
            values.provider_id.as_str(),
            values.configuration_id.as_str(),
            values.target_id.as_str(),
            values.device_id.as_str(),
            values.materialization_permission.as_str(),
        ] {
            require_identifier(identifier)?;
        }
        validate_data_types(&values)?;
        Ok(Self { values })
    }

    /// Returns the engine identity.
    pub fn engine_id(&self) -> &str {
        &self.values.engine_id
    }

    /// Returns the backend identity.
    pub fn backend_id(&self) -> &str {
        &self.values.backend_id
    }

    /// Returns the provider identity.
    pub fn provider_id(&self) -> &str {
        &self.values.provider_id
    }

    /// Returns the configuration identity.
    pub fn configuration_id(&self) -> &str {
        &self.values.configuration_id
    }

    /// Returns the target identity.
    pub fn target_id(&self) -> &str {
        &self.values.target_id
    }

    /// Returns the device identity.
    pub fn device_id(&self) -> &str {
        &self.values.device_id
    }

    /// Returns the master parameter data type.
    pub const fn master_data_type(&self) -> NumericDataType {
        self.values.master_data_type
    }

    /// Returns the compute data type.
    pub const fn compute_data_type(&self) -> NumericDataType {
        self.values.compute_data_type
    }

    /// Returns the accumulation data type.
    pub const fn accumulation_data_type(&self) -> NumericDataType {
        self.values.accumulation_data_type
    }

    /// Returns the storage data type.
    pub const fn storage_data_type(&self) -> NumericDataType {
        self.values.storage_data_type
    }

    /// Returns the materialization permission identity.
    pub fn materialization_permission(&self) -> &str {
        &self.values.materialization_permission
    }
}

fn validate_data_types(values: &ExecutionConfigurationValues) -> Result<(), ConfigurationError> {
    if values.master_data_type != NumericDataType::Float32 {
        return Err(ConfigurationError::Semantic("master_dtype must be fp32"));
    }
    if values.compute_data_type == NumericDataType::Float64
        || values.storage_data_type == NumericDataType::Float64
    {
        return Err(ConfigurationError::Semantic(
            "compute and storage data types cannot be fp64",
        ));
    }
    if !matches!(
        values.accumulation_data_type,
        NumericDataType::Float32 | NumericDataType::Float64
    ) {
        return Err(ConfigurationError::Semantic(
            "accumulation_dtype must be fp32 or fp64",
        ));
    }
    Ok(())
}

fn require_identifier(value: &str) -> Result<(), ConfigurationError> {
    let bytes = value.as_bytes();
    if bytes
        .first()
        .is_none_or(|first| !first.is_ascii_lowercase())
    {
        return Err(invalid_identifier());
    }
    let mut follows_separator = false;
    for byte in &bytes[1..] {
        if byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_' {
            follows_separator = false;
        } else if matches!(*byte, b'.' | b'-') && !follows_separator {
            follows_separator = true;
        } else {
            return Err(invalid_identifier());
        }
    }
    if follows_separator {
        return Err(invalid_identifier());
    }
    Ok(())
}

const fn invalid_identifier() -> ConfigurationError {
    ConfigurationError::Semantic("execution identity must be a registered ASCII identifier")
}
