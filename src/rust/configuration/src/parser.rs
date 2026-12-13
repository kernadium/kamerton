//! Strict canonical parser for the closed configuration wire record.

use super::admission::{
    ParsedConfigurationValues, ParsedExecutionConfigurationValues, ParsedModelConfigurationValues,
    ParsedOptimizerConfigurationValues,
};
use super::canonical_json::{CanonicalCursor, validate_document_contract};
use super::{CONTRACT_ID, ConfigurationError, LossIdentity, WorkloadConfiguration};

pub(super) fn parse_configuration_document(bytes: &[u8]) -> Result<(), ConfigurationError> {
    validate_document_contract(bytes, CONTRACT_ID)
}

pub(super) fn parse_configuration_values(
    bytes: &[u8],
) -> Result<ParsedConfigurationValues, ConfigurationError> {
    let mut cursor = CanonicalCursor::new(bytes)?;
    cursor.expect(b"{\"contract_id\":")?;
    if cursor.string_value()? != CONTRACT_ID {
        return Err(ConfigurationError::Semantic(
            "configuration contract_id is unsupported",
        ));
    }
    cursor.expect(b",\"execution_configuration\":")?;
    let execution = parse_execution(&mut cursor)?;
    cursor.expect(b",\"model_configuration\":")?;
    let model = parse_model(&mut cursor)?;
    cursor.expect(b",\"optimizer_configuration\":")?;
    let optimizer = parse_optimizer(&mut cursor)?;
    cursor.expect(b",\"workload_configuration\":")?;
    let workload = parse_workload(&mut cursor)?;
    cursor.expect(b"}")?;
    if !cursor.finished() {
        return Err(ConfigurationError::Syntax(
            "configuration has trailing bytes",
        ));
    }
    Ok(ParsedConfigurationValues {
        execution,
        model,
        optimizer,
        workload,
    })
}

fn parse_execution(
    cursor: &mut CanonicalCursor<'_>,
) -> Result<ParsedExecutionConfigurationValues, ConfigurationError> {
    cursor.expect(b"{\"accumulation_dtype\":")?;
    let accumulation_data_type = cursor.string_value()?;
    cursor.expect(b",\"backend_id\":")?;
    let backend_id = cursor.string_value()?;
    cursor.expect(b",\"compute_dtype\":")?;
    let compute_data_type = cursor.string_value()?;
    cursor.expect(b",\"configuration_id\":")?;
    let configuration_id = cursor.string_value()?;
    cursor.expect(b",\"device_id\":")?;
    let device_id = cursor.string_value()?;
    cursor.expect(b",\"engine_id\":")?;
    let engine_id = cursor.string_value()?;
    cursor.expect(b",\"master_dtype\":")?;
    let master_data_type = cursor.string_value()?;
    cursor.expect(b",\"materialization_permission\":")?;
    let materialization_permission = cursor.string_value()?;
    cursor.expect(b",\"provider_id\":")?;
    let provider_id = cursor.string_value()?;
    cursor.expect(b",\"storage_dtype\":")?;
    let storage_data_type = cursor.string_value()?;
    cursor.expect(b",\"target_id\":")?;
    let target_id = cursor.string_value()?;
    cursor.expect(b"}")?;
    Ok(ParsedExecutionConfigurationValues {
        engine_id,
        backend_id,
        provider_id,
        configuration_id,
        target_id,
        device_id,
        master_data_type,
        compute_data_type,
        accumulation_data_type,
        storage_data_type,
        materialization_permission,
    })
}

fn parse_model(
    cursor: &mut CanonicalCursor<'_>,
) -> Result<ParsedModelConfigurationValues, ConfigurationError> {
    cursor.expect(b"{\"block_count\":")?;
    let block_count = cursor.integer_value()?;
    cursor.expect(b",\"input_width\":")?;
    let input_width = cursor.integer_value()?;
    cursor.expect(b",\"intermediate_width\":")?;
    let intermediate_width = cursor.integer_value()?;
    cursor.expect(b",\"model_width\":")?;
    let model_width = cursor.integer_value()?;
    cursor.expect(b",\"output_bias\":")?;
    let output_bias = cursor.boolean_value()?;
    cursor.expect(b",\"output_width\":")?;
    let output_width = cursor.integer_value()?;
    cursor.expect(b",\"rms_epsilon\":")?;
    let rms_epsilon = cursor.finite_number()?;
    cursor.expect(b"}")?;
    Ok(ParsedModelConfigurationValues {
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
        rms_epsilon,
    })
}

fn parse_workload(
    cursor: &mut CanonicalCursor<'_>,
) -> Result<Option<WorkloadConfiguration>, ConfigurationError> {
    if cursor.starts_with(b"null") {
        cursor.expect(b"null")?;
        return Ok(None);
    }
    cursor.expect(b"{\"batch_size\":")?;
    let batch_size = super::admission::checked_dimension(cursor.integer_value()?)?;
    cursor.expect(b",\"loss_identity\":")?;
    let loss_identity = if cursor.starts_with(b"null") {
        cursor.expect(b"null")?;
        None
    } else {
        Some(LossIdentity::parse(&cursor.string_value()?)?)
    };
    cursor.expect(b"}")?;
    WorkloadConfiguration::new(batch_size, loss_identity).map(Some)
}

fn parse_optimizer(
    cursor: &mut CanonicalCursor<'_>,
) -> Result<ParsedOptimizerConfigurationValues, ConfigurationError> {
    if cursor.starts_with(b"null") {
        cursor.expect(b"null")?;
        return Ok(ParsedOptimizerConfigurationValues::GraphOnly);
    }
    cursor.expect(b"{\"beta_one\":")?;
    let beta_one = cursor.finite_number()?;
    cursor.expect(b",\"beta_two\":")?;
    let beta_two = cursor.finite_number()?;
    cursor.expect(b",\"learning_rate\":")?;
    let learning_rate = cursor.finite_number()?;
    cursor.expect(b",\"optimizer_epsilon\":")?;
    let optimizer_epsilon = cursor.finite_number()?;
    cursor.expect(b",\"optimizer_variant\":")?;
    let optimizer_variant = cursor.string_value()?;
    cursor.expect(b",\"variant_payload\":{},\"weight_decay\":")?;
    let weight_decay = cursor.finite_number()?;
    cursor.expect(b"}")?;
    Ok(ParsedOptimizerConfigurationValues::Training {
        beta_one,
        beta_two,
        learning_rate,
        optimizer_epsilon,
        optimizer_variant,
        weight_decay,
    })
}
