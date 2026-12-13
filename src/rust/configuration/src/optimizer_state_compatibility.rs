//! Closed twelve-field OPT-STATE-001 continuation identity.

use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex};

use super::canonical_json::CanonicalCursor;
use super::serialization::format_canonical_number;
use super::{AdmittedConfiguration, ConfigurationError, NumericDataType, OptimizerVariant};

/// Exact upper bound demonstrated by the approved maximal projection.
pub const MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT: usize = 707;

/// Immutable current compatibility record, independent of workload and step policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateCompatibility {
    model_sha256: String,
    optimizer_variant: OptimizerVariant,
    master_data_type: NumericDataType,
    beta_one_bits: u32,
    beta_two_bits: u32,
}

impl OptimizerStateCompatibility {
    /// Independently derives compatibility from an authenticated target configuration.
    pub fn derive(configuration: &AdmittedConfiguration) -> Result<Self, ConfigurationError> {
        let optimizer =
            configuration
                .optimizer_configuration()
                .ok_or(ConfigurationError::Semantic(
                    "optimizer-state compatibility requires training configuration",
                ))?;
        Self::new(
            super::model_sha256(configuration.model_configuration())?,
            optimizer.optimizer_variant(),
            configuration.execution_configuration().master_data_type(),
            optimizer.beta_one(),
            optimizer.beta_two(),
        )
    }

    fn new(
        model_sha256: String,
        optimizer_variant: OptimizerVariant,
        master_data_type: NumericDataType,
        beta_one: f32,
        beta_two: f32,
    ) -> Result<Self, ConfigurationError> {
        if !is_lowercase_sha256_hex(&model_sha256) || master_data_type != NumericDataType::Float32 {
            return Err(invalid_projection());
        }
        for beta in [beta_one, beta_two] {
            if !(0.0..1.0).contains(&beta) || beta.to_bits() == 0x8000_0000 {
                return Err(invalid_projection());
            }
        }
        Ok(Self {
            model_sha256,
            optimizer_variant,
            master_data_type,
            beta_one_bits: beta_one.to_bits(),
            beta_two_bits: beta_two.to_bits(),
        })
    }

    /// Returns the model-only identity, never a complete configuration identity.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// Returns the codec-owning optimizer variant.
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Encodes the exact closed projection in RFC8785 field and number order.
    pub fn serialize(&self) -> Result<Vec<u8>, ConfigurationError> {
        Ok(format!(
            concat!("{{\"beta_one\":{},\"beta_two\":{},",
            "\"bias_correction_freeze_reset_semantics_id\":\"cohort_bias_correction_freeze_reset_v1\",",
            "\"master_dtype\":\"{}\",\"model_sha256\":\"{}\",",
            "\"optimizer_algorithm_id\":\"adamw_with_cohort_products_v1\",",
            "\"optimizer_state_codec_id\":\"{}\",",
            "\"optimizer_state_encoding_id\":\"optimizer_state_tensorpack_and_ledger_v1\",",
            "\"optimizer_variant\":\"{}\",",
            "\"parameter_cohort_layout_id\":\"residual_swiglu_mlp_update_cohorts_v1\",",
            "\"parameter_role_assignment_id\":\"residual_swiglu_mlp_parameter_roles_v1\",",
            "\"projection_name\":\"optimizer_state_compatibility_sha256\"}}"),
            format_canonical_number(f64::from(f32::from_bits(self.beta_one_bits)))?,
            format_canonical_number(f64::from(f32::from_bits(self.beta_two_bits)))?,
            self.master_data_type.identifier(), self.model_sha256,
            self.codec_id(), self.optimizer_variant.identifier(),
        ).into_bytes())
    }

    /// Computes the exact canonical projection digest.
    pub fn sha256(&self) -> Result<String, ConfigurationError> {
        self.serialize().map(|bytes| sha256_hex(&bytes))
    }

    /// Validates a persisted closed record, including independently materialized betas.
    pub fn parse(bytes: &[u8]) -> Result<Self, ConfigurationError> {
        if bytes.len() > MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT {
            return Err(invalid_projection());
        }
        let mut cursor = CanonicalCursor::new(bytes)?;
        cursor.expect(b"{\"beta_one\":")?;
        let beta_one = cursor.finite_number()? as f32;
        cursor.expect(b",\"beta_two\":")?;
        let beta_two = cursor.finite_number()? as f32;
        cursor.expect(b",\"bias_correction_freeze_reset_semantics_id\":\"cohort_bias_correction_freeze_reset_v1\",\"master_dtype\":")?;
        let master = NumericDataType::parse(&cursor.string_value()?)?;
        cursor.expect(b",\"model_sha256\":")?;
        let model_sha256 = cursor.string_value()?;
        cursor.expect(b",\"optimizer_algorithm_id\":\"adamw_with_cohort_products_v1\",\"optimizer_state_codec_id\":")?;
        let codec_id = cursor.string_value()?;
        cursor.expect(b",\"optimizer_state_encoding_id\":\"optimizer_state_tensorpack_and_ledger_v1\",\"optimizer_variant\":")?;
        let variant = OptimizerVariant::parse(&cursor.string_value()?)?;
        cursor.expect(b",\"parameter_cohort_layout_id\":\"residual_swiglu_mlp_update_cohorts_v1\",\"parameter_role_assignment_id\":\"residual_swiglu_mlp_parameter_roles_v1\",\"projection_name\":\"optimizer_state_compatibility_sha256\"}")?;
        let value = Self::new(model_sha256, variant, master, beta_one, beta_two)?;
        if !cursor.finished() || codec_id != value.codec_id() || value.serialize()? != bytes {
            return Err(invalid_projection());
        }
        Ok(value)
    }

    /// Names the first unequal field in the approved comparison order.
    /// Fixed closed identifiers have already been checked during admission.
    pub fn first_mismatch(&self, target: &Self) -> Option<&'static str> {
        if self.model_sha256 != target.model_sha256 {
            Some("model_sha256")
        } else if self.optimizer_variant != target.optimizer_variant {
            Some("optimizer_variant")
        } else if self.master_data_type != target.master_data_type {
            Some("master_dtype")
        } else if self.beta_one_bits != target.beta_one_bits {
            Some("beta_one")
        } else if self.beta_two_bits != target.beta_two_bits {
            Some("beta_two")
        } else {
            None
        }
    }

    const fn codec_id(&self) -> &'static str {
        match self.optimizer_variant {
            OptimizerVariant::AdamW32 => "fp32_moment_tensors_v1",
            OptimizerVariant::HybridBlockwiseAdamW8Bit => "dynamic_blockwise_q8_moment_tensors_v1",
        }
    }

    /// Compares a native mutation's model and optimizer values against this admitted identity.
    ///
    /// The retained master dtype is unchanged; model and beta products cannot be reinterpreted
    /// between load and apply. Returns an error when the target projection cannot be derived.
    pub fn first_mutation_mismatch(
        &self,
        model: &super::ModelConfiguration,
        optimizer: &super::OptimizerConfiguration,
    ) -> Result<Option<&'static str>, ConfigurationError> {
        let target = Self::new(
            super::model_sha256(model)?,
            optimizer.optimizer_variant(),
            self.master_data_type,
            optimizer.beta_one(),
            optimizer.beta_two(),
        )?;
        Ok(self.first_mismatch(&target))
    }
}

fn invalid_projection() -> ConfigurationError {
    ConfigurationError::Semantic(
        "optimizer_state_compatibility must be the closed current projection",
    )
}
