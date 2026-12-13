//! NAMESPACE-001 model-only canonical identity, excluding workload and execution.

use super::serialization::format_canonical_number;
use super::{ConfigurationError, ModelConfiguration};
use kamerton_cryptography::sha256_hex;

/// Produces the exact nine-field model identity projection selected by NAMESPACE-001.
pub fn model_identity_bytes(model: &ModelConfiguration) -> Result<Vec<u8>, ConfigurationError> {
    Ok(format!(
        "{{\"block_count\":{},\"input_width\":{},\"intermediate_width\":{},\"model_graph_semantics_id\":\"residual_swiglu_mlp_v1\",\"model_width\":{},\"output_bias\":{},\"output_width\":{},\"projection_name\":\"model_sha256\",\"rms_epsilon\":{}}}",
        model.block_count(), model.input_width(), model.intermediate_width(),
        model.model_width(), model.output_bias(), model.output_width(),
        format_canonical_number(model.rms_epsilon())?,
    ).into_bytes())
}

/// Hashes the exact model-only projection without initialization or workload lineage.
pub fn model_sha256(model: &ModelConfiguration) -> Result<String, ConfigurationError> {
    model_identity_bytes(model).map(|bytes| sha256_hex(&bytes))
}
