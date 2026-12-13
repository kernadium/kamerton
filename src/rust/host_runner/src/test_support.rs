//! Shared runner report and execution-configuration fixtures for Burn and CubeCL tests.

use std::error::Error;

use kamerton_configuration::{
    ExecutionConfiguration as AdmittedExecutionConfiguration, ExecutionConfigurationValues,
    NumericDataType,
};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues,
    ExecutionConfiguration, ProtocolJsonValue, serialize_report,
};

/// Builds one BF16 execution configuration with FP32 master/accumulation and forbidden
/// materialization for Burn and CubeCL stored-answer suites.
///
/// # Errors
///
/// Returns the configuration validation message when any identity field is invalid.
pub fn bf16_execution_configuration(
    engine_id: &str,
    backend_id: &str,
    provider_id: &str,
    configuration_id: &str,
    target_id: &str,
    device_id: &str,
) -> Result<AdmittedExecutionConfiguration, String> {
    AdmittedExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: engine_id.to_owned(),
        backend_id: backend_id.to_owned(),
        provider_id: provider_id.to_owned(),
        configuration_id: configuration_id.to_owned(),
        target_id: target_id.to_owned(),
        device_id: device_id.to_owned(),
        master_data_type: NumericDataType::Float32,
        compute_data_type: NumericDataType::Bfloat16,
        accumulation_data_type: NumericDataType::Float32,
        storage_data_type: NumericDataType::Bfloat16,
        materialization_permission: "forbid".into(),
    })
    .map_err(|error| error.to_string())
}

/// Encodes one canonical successful engine report fixture as UTF-8 JSON.
///
/// # Errors
///
/// Returns an error if report serialization or UTF-8 conversion fails.
pub fn encode_successful_engine_report(
    verb: &str,
    request_id: &str,
    request_sha256: &str,
    execution: ExecutionConfiguration,
    inputs: Vec<ArtifactReference>,
    outputs: Vec<ArtifactReference>,
    provenance: ProtocolJsonValue,
) -> Result<String, Box<dyn Error>> {
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request_id.into(),
        request_sha256: request_sha256.into(),
        verb: verb.into(),
        status: "success".into(),
        exit_code: 0,
        requested_execution: execution.clone(),
        resolved_execution: execution,
        inputs: inputs.into(),
        outputs: outputs.into(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance,
    });
    Ok(String::from_utf8(serialize_report(&report)?)?)
}

/// Encodes one canonical successful `apply-optimizer` engine report fixture as UTF-8 JSON.
///
/// # Errors
///
/// Returns an error if report serialization or UTF-8 conversion fails.
pub fn encode_apply_optimizer_report(
    execution: ExecutionConfiguration,
    inputs: Vec<ArtifactReference>,
    outputs: Vec<ArtifactReference>,
    provenance: ProtocolJsonValue,
) -> Result<String, Box<dyn Error>> {
    encode_successful_engine_report(
        "apply-optimizer",
        "apply-1",
        &"e".repeat(64),
        execution,
        inputs,
        outputs,
        provenance,
    )
}

/// Builds a canonical `init-1` JSON request envelope for one-block Burn process boundary tests.
#[must_use]
pub fn init_request_json(
    execution: &str,
    rms_epsilon: &str,
    workload: &str,
    seed_byte_count: usize,
    seed_sha256: &str,
) -> String {
    let configuration = format!(
        r#"{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{execution},"model_configuration":{{"block_count":1,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":false,"output_width":2,"rms_epsilon":{rms_epsilon}}},"optimizer_configuration":null,"workload_configuration":{workload}}}"#
    );
    format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{{"contract_id":"kamerton:initialization:1.0","media_type":"application/json","name":"initialization_record","path":"out/record.json"}},{{"contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"initial_parameters","path":"out/parameters.tpk"}}],"inputs":[{{"byte_count":"{seed_byte_count}","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"initialization_input","path":"seed.json","sha256":"{seed_sha256}"}}],"output_directory":"out","request_id":"init-1","requested_execution":{execution},"verb":"init"}}"#
    )
}

/// Applies one shared backward refusal mutation common to engine process suites, returning
/// `true` when `mutation` matched a shared case.
///
/// `update_input` receives `(role, Some(bytes))` to insert/replace an input or `(role, None)`
/// to remove an input role.
pub fn apply_common_backward_refusal_mutation(
    mutation: &str,
    configuration: &mut String,
    outputs: &mut Vec<String>,
    mut update_input: impl FnMut(&str, Option<&[u8]>),
) -> bool {
    match mutation {
        "missing_target" => update_input("target", None),
        "missing_gradient" => outputs.retain(|role| role != "gradient_snapshot"),
        "null_loss" => {
            *configuration = configuration.replace("\"mean_squared_error\"", "null");
        }
        "cache_import" => update_input("activation_cache", Some(b"{}")),
        "cache_export" => outputs.push("activation_cache".to_owned()),
        "unpaired_diagnostic" => update_input("diagnostic_capture_selection", Some(b"{}")),
        "reset_without_report" => update_input("last_reset_event", Some(b"{}")),
        _ => return false,
    }
    true
}
