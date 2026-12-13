//! Exact RFC 8785 serialization for the closed configuration record.

use kamerton_contracts::v1::format_configuration_binary64;

use super::{CONTRACT_ID, ConfigurationError, ConfigurationRecord};

/// Serializes one validated configuration to its exact canonical JSON bytes.
pub fn serialize_configuration(
    record: &ConfigurationRecord,
) -> Result<Vec<u8>, ConfigurationError> {
    let mut text = String::from("{\"contract_id\":\"");
    text.push_str(CONTRACT_ID);
    text.push_str("\",");
    append_execution(&mut text, record);
    text.push(',');
    append_model(&mut text, record)?;
    text.push(',');
    append_optimizer(&mut text, record)?;
    append_workload(&mut text, record);
    text.push('}');
    Ok(text.into_bytes())
}

/// Formats a finite configuration number through the contracts-owned writer.
///
/// # Errors
/// Returns a semantic refusal for NaN or infinity.
pub fn format_canonical_number(value: f64) -> Result<String, ConfigurationError> {
    format_configuration_binary64(value)
        .map_err(|_| ConfigurationError::Semantic("canonical JSON numbers must be finite"))
}

fn append_quoted(target: &mut String, value: &str) {
    target.push('"');
    target.push_str(value);
    target.push('"');
}

fn append_string_field(target: &mut String, name: &str, value: &str) {
    append_quoted(target, name);
    target.push(':');
    append_quoted(target, value);
}

fn append_integer_field(target: &mut String, name: &str, value: i32) {
    append_quoted(target, name);
    target.push(':');
    target.push_str(&value.to_string());
}

fn append_number_field(
    target: &mut String,
    name: &str,
    value: f64,
) -> Result<(), ConfigurationError> {
    append_quoted(target, name);
    target.push(':');
    target.push_str(&format_canonical_number(value)?);
    Ok(())
}

fn append_execution(target: &mut String, record: &ConfigurationRecord) {
    let value = record.execution_configuration();
    target.push_str("\"execution_configuration\":{");
    append_string_field(
        target,
        "accumulation_dtype",
        value.accumulation_data_type().identifier(),
    );
    target.push(',');
    append_string_field(target, "backend_id", value.backend_id());
    target.push(',');
    append_string_field(
        target,
        "compute_dtype",
        value.compute_data_type().identifier(),
    );
    target.push(',');
    append_string_field(target, "configuration_id", value.configuration_id());
    target.push(',');
    append_string_field(target, "device_id", value.device_id());
    target.push(',');
    append_string_field(target, "engine_id", value.engine_id());
    target.push(',');
    append_string_field(
        target,
        "master_dtype",
        value.master_data_type().identifier(),
    );
    target.push(',');
    append_string_field(
        target,
        "materialization_permission",
        value.materialization_permission(),
    );
    target.push(',');
    append_string_field(target, "provider_id", value.provider_id());
    target.push(',');
    append_string_field(
        target,
        "storage_dtype",
        value.storage_data_type().identifier(),
    );
    target.push(',');
    append_string_field(target, "target_id", value.target_id());
    target.push('}');
}

fn append_model(
    target: &mut String,
    record: &ConfigurationRecord,
) -> Result<(), ConfigurationError> {
    let value = record.model_configuration();
    target.push_str("\"model_configuration\":{");
    append_integer_field(target, "block_count", value.block_count());
    target.push(',');
    append_integer_field(target, "input_width", value.input_width());
    target.push(',');
    append_integer_field(target, "intermediate_width", value.intermediate_width());
    target.push(',');
    append_integer_field(target, "model_width", value.model_width());
    target.push_str(if value.output_bias() {
        ",\"output_bias\":true,"
    } else {
        ",\"output_bias\":false,"
    });
    append_integer_field(target, "output_width", value.output_width());
    target.push(',');
    append_number_field(target, "rms_epsilon", value.rms_epsilon())?;
    target.push('}');
    Ok(())
}

fn append_workload(target: &mut String, record: &ConfigurationRecord) {
    target.push_str(",\"workload_configuration\":");
    let Some(value) = record.workload_configuration() else {
        target.push_str("null");
        return;
    };
    target.push('{');
    append_integer_field(target, "batch_size", value.batch_size());
    target.push_str(",\"loss_identity\":");
    match value.loss_identity() {
        Some(loss_identity) => append_quoted(target, loss_identity.identifier()),
        None => target.push_str("null"),
    }
    target.push('}');
}

fn append_optimizer(
    target: &mut String,
    record: &ConfigurationRecord,
) -> Result<(), ConfigurationError> {
    let Some(value) = record.optimizer_configuration() else {
        target.push_str("\"optimizer_configuration\":null");
        return Ok(());
    };
    target.push_str("\"optimizer_configuration\":{");
    append_number_field(target, "beta_one", f64::from(value.beta_one()))?;
    target.push(',');
    append_number_field(target, "beta_two", f64::from(value.beta_two()))?;
    target.push(',');
    append_number_field(target, "learning_rate", f64::from(value.learning_rate()))?;
    target.push(',');
    append_number_field(
        target,
        "optimizer_epsilon",
        f64::from(value.optimizer_epsilon()),
    )?;
    target.push(',');
    append_string_field(
        target,
        "optimizer_variant",
        value.optimizer_variant().identifier(),
    );
    target.push_str(",\"variant_payload\":{},");
    append_number_field(target, "weight_decay", f64::from(value.weight_decay()))?;
    target.push('}');
    Ok(())
}
