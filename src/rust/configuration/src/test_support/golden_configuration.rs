//! Immutable golden configuration copies and init setup shared by Rust-family tests.

use std::error::Error;

/// Exact adversarial configuration fixture.
pub const ADVERSARIAL: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_adversarial_cross_entropy_biasless_single_apply_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Exact adamw32 mse configuration fixture.
pub const ADAMW32_MSE: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_adamw32_mse_biasless_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":3,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.999999974752427e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}}"#;

/// Exact adamw32 cross entropy configuration fixture.
pub const ADAMW32_CROSS_ENTROPY: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_adamw32_cross_entropy_output_bias_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":true,"output_width":63,"rms_epsilon":9.999999974752427e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Exact hybrid cross entropy configuration fixture.
pub const HYBRID_CROSS_ENTROPY: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_hybrid_cross_entropy_output_bias_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":true,"output_width":63,"rms_epsilon":9.999999974752427e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"hybrid_blockwise_adamw8bit","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Exact benign mse configuration fixture.
pub const BENIGN_MSE: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_benign_mse_output_bias_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":true,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}}"#;

/// Exact benign cross entropy configuration fixture.
pub const BENIGN_CROSS_ENTROPY: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"fp32","configuration_id":"scen001_benign_cross_entropy_biasless_fp32","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Exact oracle training configuration fixture.
pub const ORACLE_TRAINING: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"case1a_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":8,"intermediate_width":11,"model_width":8,"output_bias":false,"output_width":7,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Exact oracle graph only configuration fixture.
pub const ORACLE_GRAPH_ONLY: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"case1a_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":8,"intermediate_width":11,"model_width":8,"output_bias":false,"output_width":7,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":null}"#;

/// Exact benign mse bf16 configuration fixture.
pub const BENIGN_MSE_BF16: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"scen001_benign_mse_output_bias_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":true,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}}"#;

/// Exact benign cross entropy bf16 configuration fixture.
pub const BENIGN_CROSS_ENTROPY_BF16: &str = r#"{"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"scen001_benign_cross_entropy_biasless_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}}"#;

/// Golden identities of one training case and its initialization lineage.
pub struct GoldenCase {
    /// Current suite case identity.
    pub roster_id: &'static str,
    /// Authored exact configuration bytes.
    pub configuration: &'static str,
    /// Whether seeded init must reproduce the full golden parameter lineage.
    pub seeded_parameters: bool,
}

/// One training fixture and its expected initialization lineage.
pub const ADVERSARIAL_CASE: GoldenCase = GoldenCase {
    configuration: ADVERSARIAL,
    roster_id: "1-adv",
    seeded_parameters: false,
};
/// One training fixture and its expected initialization lineage.
pub const ADAMW32_MSE_CASE: GoldenCase = GoldenCase {
    configuration: ADAMW32_MSE,
    roster_id: "2a",
    seeded_parameters: true,
};
/// One training fixture and its expected initialization lineage.
pub const ADAMW32_CROSS_ENTROPY_CASE: GoldenCase = GoldenCase {
    configuration: ADAMW32_CROSS_ENTROPY,
    roster_id: "2b",
    seeded_parameters: true,
};
/// One training fixture and its expected initialization lineage.
pub const HYBRID_CROSS_ENTROPY_CASE: GoldenCase = GoldenCase {
    configuration: HYBRID_CROSS_ENTROPY,
    roster_id: "3",
    seeded_parameters: true,
};

/// Replaces only execution and workload for an init request.
///
/// # Errors
/// Returns an error when either required flat object is absent or incomplete.
pub fn bind_to_init(
    configuration: &str,
    requested_execution: &str,
) -> Result<String, Box<dyn Error>> {
    let execution = flat_member(configuration, "\"execution_configuration\":")?;
    let workload = flat_member(configuration, "\"workload_configuration\":")?;
    Ok(configuration
        .replacen(
            execution,
            &format!("\"execution_configuration\":{requested_execution}"),
            1,
        )
        .replacen(workload, "\"workload_configuration\":null", 1))
}

fn flat_member<'a>(document: &'a str, key: &str) -> Result<&'a str, Box<dyn Error>> {
    let start = document.find(key).ok_or("member is absent")?;
    let end = document[start..]
        .find('}')
        .ok_or("member is not a flat object")?
        + start
        + 1;
    Ok(&document[start..end])
}
