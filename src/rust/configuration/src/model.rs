//! Validated GRAPH-001 model configuration values.

use super::ConfigurationError;

const MAXIMUM_BLOCK_COUNT: i32 = 100_000_000;
const BINARY32_BYTE_COUNT: u64 = 4;

/// Candidate values used to construct one model configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelConfigurationValues {
    /// Input feature width.
    pub input_width: i32,
    /// Residual model width.
    pub model_width: i32,
    /// Gated intermediate width.
    pub intermediate_width: i32,
    /// Residual block count.
    pub block_count: i32,
    /// Output feature width.
    pub output_width: i32,
    /// Whether the output projection owns a bias.
    pub output_bias: bool,
    /// Positive finite RMS normalization epsilon.
    pub rms_epsilon: f64,
}

/// Validated immutable value identity for one GRAPH-001 model configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelConfiguration {
    values: ModelConfigurationValues,
}

impl ModelConfiguration {
    /// Validates and materializes all model fields and parameter inventory arithmetic.
    pub fn new(values: ModelConfigurationValues) -> Result<Self, ConfigurationError> {
        require_dimension(values.input_width, i32::MAX)?;
        require_dimension(values.model_width, i32::MAX)?;
        require_dimension(values.intermediate_width, i32::MAX)?;
        require_dimension(values.block_count, MAXIMUM_BLOCK_COUNT)?;
        require_dimension(values.output_width, i32::MAX)?;
        if !values.rms_epsilon.is_finite() || values.rms_epsilon <= 0.0 {
            return Err(ConfigurationError::Semantic(
                "rms_epsilon must be finite and greater than zero",
            ));
        }
        validate_parameter_inventory(values)?;
        Ok(Self { values })
    }

    /// Returns the input feature width.
    pub const fn input_width(&self) -> i32 {
        self.values.input_width
    }

    /// Returns the residual model width.
    pub const fn model_width(&self) -> i32 {
        self.values.model_width
    }

    /// Returns the gated intermediate width.
    pub const fn intermediate_width(&self) -> i32 {
        self.values.intermediate_width
    }

    /// Returns the residual block count.
    pub const fn block_count(&self) -> i32 {
        self.values.block_count
    }

    /// Returns the output feature width.
    pub const fn output_width(&self) -> i32 {
        self.values.output_width
    }

    /// Returns whether the output projection owns a bias.
    pub const fn output_bias(&self) -> bool {
        self.values.output_bias
    }

    /// Returns the RMS normalization epsilon.
    pub const fn rms_epsilon(&self) -> f64 {
        self.values.rms_epsilon
    }
}

fn require_dimension(value: i32, maximum: i32) -> Result<(), ConfigurationError> {
    if value < 1 || value > maximum {
        return Err(ConfigurationError::Semantic(
            "model dimension is outside its closed positive range",
        ));
    }
    Ok(())
}

fn checked_multiply(left: u64, right: u64) -> Result<u64, ConfigurationError> {
    left.checked_mul(right).ok_or(ConfigurationError::Semantic(
        "parameter inventory overflows unsigned 64-bit arithmetic",
    ))
}

fn checked_add(left: u64, right: u64) -> Result<u64, ConfigurationError> {
    left.checked_add(right).ok_or(ConfigurationError::Semantic(
        "parameter inventory overflows unsigned 64-bit arithmetic",
    ))
}

fn validate_parameter_inventory(
    values: ModelConfigurationValues,
) -> Result<(), ConfigurationError> {
    let model = values.model_width as u64;
    let input_projection = checked_multiply(model, values.input_width as u64)?;
    let one_projection = checked_multiply(model, values.intermediate_width as u64)?;
    let one_block = checked_multiply(one_projection, 3)?;
    let block_matrices = checked_multiply(one_block, values.block_count as u64)?;
    let output_projection = checked_multiply(values.output_width as u64, model)?;
    let normalization_scales = checked_multiply(model, values.block_count as u64 + 1)?;

    let mut total = checked_add(input_projection, block_matrices)?;
    total = checked_add(total, output_projection)?;
    total = checked_add(total, normalization_scales)?;
    if values.output_bias {
        total = checked_add(total, values.output_width as u64)?;
    }
    let _ = checked_multiply(total, BINARY32_BYTE_COUNT)?;
    Ok(())
}
