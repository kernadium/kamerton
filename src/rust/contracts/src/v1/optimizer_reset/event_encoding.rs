//! Exact current reset-event representation with the uniform source-owned semantic meanings.

use super::{
    OptimizerResetEvent as SharedResetEvent, OptimizerResetEventSlice,
    OptimizerResetRepresentationError,
};

pub(super) const ACTION_PREFIX: &str = "{\"action_identity_sha256\":\"";
pub(super) const FORMATS_PREFIX: &str = "\",\"file_format_versions\":";
pub(super) const INITIALIZATION_PREFIX: &str = ",\"initialization_event_identity_sha256\":\"";
pub(super) const VARIANT_PREFIX: &str = "\",\"optimizer_variant\":\"";
pub(super) const SEED_PREFIX: &str = "\",\"parameter_seed\":\"";
pub(super) const POLICY_PREFIX: &str = "\",\"policy_identity_sha256\":";
pub(super) const POST_LEDGER_PREFIX: &str = ",\"post_neuron_reset_generation_ledger_sha256\":\"";
pub(super) const POST_GENERATION_PREFIX: &str = "\",\"post_parameter_generation_id\":\"";
pub(super) const PRE_LEDGER_PREFIX: &str = "\",\"pre_neuron_reset_generation_ledger_sha256\":\"";
pub(super) const PRE_GENERATION_PREFIX: &str = "\",\"pre_parameter_generation_id\":\"";
pub(super) const PROTOCOL_PREFIX: &str = "\",\"protocol_versions\":";
pub(super) const SCHEMA_PREFIX: &str = ",\"schema\":\"";
pub(super) const SPEC_PREFIX: &str = ",\"spec_versions\":";
pub(super) const SLICES_PREFIX: &str = ",\"selected_slices\":[";
pub(super) const BLOCK_PREFIX: &str = "{\"block_number\":\"";
pub(super) const INTERMEDIATE_PREFIX: &str = "\",\"intermediate_index\":\"";
pub(super) const GENERATION_PREFIX: &str = "\",\"neuron_reset_generation\":";
pub(super) const DOWN_PREFIX: &str = ",\"reset_slice_sha256\":{\"down_projection_column\":\"";
pub(super) const GATE_PREFIX: &str = "\",\"gate_projection_row\":\"";
pub(super) const UP_PREFIX: &str = "\",\"up_projection_row\":\"";
pub(super) const COHORT_PREFIX: &str = "\"},\"update_cohort_ordinal\":\"";

/// Encodes one authenticated event in the sole current v1 grammar, binding semantic maps.
///
/// # Errors
///
/// Returns an allocation or extent refusal before bytes become observable.
pub fn encode_optimizer_reset_event(
    event: &SharedResetEvent,
) -> Result<Vec<u8>, OptimizerResetRepresentationError> {
    encode_optimizer_reset_event_values(
        &super::OptimizerResetEventValues {
            action_identity_sha256: event.action_identity_sha256(),
            initialization_event_identity_sha256: event.initialization_event_identity_sha256(),
            policy_identity_sha256: event.policy_identity_sha256(),
            parameter_seed: event.parameter_seed(),
            optimizer_variant_identifier: event.optimizer_variant_identifier(),
            pre_parameter_generation_id: event.pre_parameter_generation_id(),
            post_parameter_generation_id: event.post_parameter_generation_id(),
            pre_generation_ledger_sha256: event.pre_generation_ledger_sha256(),
            post_generation_ledger_sha256: event.post_generation_ledger_sha256(),
        },
        event.selected_slices(),
        true,
    )
}

/// Encodes borrowed reset-event fields in the sole current v1 grammar, binding semantic maps.
///
/// When `include_post_generation` is false, omits `"post_parameter_generation_id"` so the host
/// optimizer hashes the exact canonical event preimage without a second JSON writer.
///
/// # Errors
///
/// Returns an authority, allocation, or extent refusal before bytes become observable.
pub fn encode_optimizer_reset_event_values(
    values: &super::OptimizerResetEventValues<'_>,
    selected_slices: &[OptimizerResetEventSlice],
    include_post_generation: bool,
) -> Result<Vec<u8>, OptimizerResetRepresentationError> {
    let maps = super::super::consumed_versions::for_record(
        super::super::consumed_versions::RecordMeaning::NeuronResetEvent,
    )
    .and_then(|versions| versions.canonical_maps())
    .map_err(|_| OptimizerResetRepresentationError::InvalidAuthority("event meanings"))?;
    let texts = maps
        .iter()
        .map(|bytes| std::str::from_utf8(bytes))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| OptimizerResetRepresentationError::InvalidAuthority("event meanings"))?;
    let policy = values
        .policy_identity_sha256
        .map_or_else(|| "null".to_owned(), |identity| format!("\"{identity}\""));
    let (post_generation_prefix, post_generation_value) = if include_post_generation {
        (POST_GENERATION_PREFIX, values.post_parameter_generation_id)
    } else {
        ("", "")
    };
    let header = [
        ACTION_PREFIX,
        values.action_identity_sha256,
        FORMATS_PREFIX,
        texts[1],
        INITIALIZATION_PREFIX,
        values.initialization_event_identity_sha256,
        VARIANT_PREFIX,
        values.optimizer_variant_identifier,
        SEED_PREFIX,
        values.parameter_seed,
        POLICY_PREFIX,
        &policy,
        POST_LEDGER_PREFIX,
        values.post_generation_ledger_sha256,
        post_generation_prefix,
        post_generation_value,
        PRE_LEDGER_PREFIX,
        values.pre_generation_ledger_sha256,
        PRE_GENERATION_PREFIX,
        values.pre_parameter_generation_id,
        PROTOCOL_PREFIX,
        texts[2],
        SCHEMA_PREFIX,
        "kamerton.neuron-reset-event/v1",
        "\"",
        SLICES_PREFIX,
    ];
    let slices = selected_slices
        .iter()
        .map(encode_slice)
        .collect::<Vec<_>>()
        .join(",");
    let tail_bytes = slices
        .len()
        .checked_add(SPEC_PREFIX.len())
        .and_then(|count| count.checked_add(texts[0].len()))
        .and_then(|count| count.checked_add(2))
        .ok_or(OptimizerResetRepresentationError::ExtentUnrepresentable)?;
    let byte_count = header
        .iter()
        .map(|piece| piece.len())
        .try_fold(tail_bytes, usize::checked_add)
        .ok_or(OptimizerResetRepresentationError::ExtentUnrepresentable)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(byte_count)
        .map_err(|_| OptimizerResetRepresentationError::AllocationFailed)?;
    for piece in header
        .into_iter()
        .chain([slices.as_str(), "]", SPEC_PREFIX, texts[0], "}"])
    {
        output.extend_from_slice(piece.as_bytes());
    }
    Ok(output)
}

fn encode_slice(slice: &OptimizerResetEventSlice) -> String {
    let selection = slice.selection();
    let coordinate = selection.coordinate();
    format!(
        "{BLOCK_PREFIX}{}{INTERMEDIATE_PREFIX}{}{GENERATION_PREFIX}{}{DOWN_PREFIX}{}{GATE_PREFIX}{}{UP_PREFIX}{}{COHORT_PREFIX}{}\"}}",
        coordinate.block_number(),
        coordinate.intermediate_index(),
        selection.neuron_reset_generation(),
        slice.down_projection_column_sha256(),
        slice.gate_projection_row_sha256(),
        slice.up_projection_row_sha256(),
        selection.update_cohort_ordinal(),
    )
}
