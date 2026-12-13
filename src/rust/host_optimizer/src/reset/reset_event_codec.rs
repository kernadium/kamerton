//! Current saved-event reader. Imported transaction generations are opaque authenticated values.

use super::cohort_layout::CohortLayout;
use super::reset::ResetFailureKind;
use super::reset_contract::RESET_EVENT_SCHEMA;
use super::{
    MAXIMUM_NEURON_RESET_GENERATION, OptimizerResetCoordinate, OptimizerResetError,
    OptimizerResetEvent, OptimizerResetEventSlice, OptimizerResetSelection,
    OptimizerStateCodecError, PayloadIdentity,
};
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use kamerton_contracts::v1::OptimizerStateWireCursor;
use kamerton_contracts::v1::{
    OptimizerResetEvent as SharedResetEvent, OptimizerResetEventValues,
    encode_optimizer_reset_event,
};
use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};

struct ParsedEventFields {
    action_identity_sha256: String,
    initialization_event_identity_sha256: String,
    policy_identity_sha256: Option<String>,
    parameter_seed: String,
    optimizer_variant: OptimizerVariant,
    selected_slices: Vec<OptimizerResetEventSlice>,
    pre_parameter_generation_id: String,
    post_parameter_generation_id: String,
    pre_generation_ledger_sha256: String,
    post_generation_ledger_sha256: String,
}

/// Authenticates exact event bytes and admits only the current closed semantic-map event format.
///
/// This reader does not execute a reset or recompute an engine-specific generation hash.
/// Unsupported or foreign record shapes are refused during admission.
///
/// # Errors
///
/// Returns a typed authentication/encoding, decision, selection or resource refusal.
pub fn decode_reset_event(
    plan: &ParameterShapePlan,
    bytes: &[u8],
    identity: &PayloadIdentity,
) -> Result<OptimizerResetEvent, OptimizerResetError> {
    let layout = CohortLayout::derive(plan)?;
    let maximum_slices = layout
        .block_count
        .checked_mul(layout.intermediate_width)
        .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
    authenticate(bytes, identity, maximum_slices)?;
    let fields = parse(bytes, maximum_slices).map_err(event_encoding_error)?;
    validate_selection(
        layout,
        &fields.selected_slices,
        &fields.pre_parameter_generation_id,
        &fields.post_parameter_generation_id,
    )?;
    let representation = SharedResetEvent::new(
        OptimizerResetEventValues {
            action_identity_sha256: &fields.action_identity_sha256,
            initialization_event_identity_sha256: &fields.initialization_event_identity_sha256,
            policy_identity_sha256: fields.policy_identity_sha256.as_deref(),
            parameter_seed: &fields.parameter_seed,
            optimizer_variant_identifier: fields.optimizer_variant.identifier(),
            pre_parameter_generation_id: &fields.pre_parameter_generation_id,
            post_parameter_generation_id: &fields.post_parameter_generation_id,
            pre_generation_ledger_sha256: &fields.pre_generation_ledger_sha256,
            post_generation_ledger_sha256: &fields.post_generation_ledger_sha256,
        },
        fields.selected_slices,
    )
    .map_err(ResetFailureKind::from)?;
    let event = OptimizerResetEvent::from_representation(representation, fields.optimizer_variant);
    let encoded =
        encode_optimizer_reset_event(event.representation()).map_err(ResetFailureKind::from)?;
    if encoded != bytes {
        return Err(OptimizerStateCodecError::InvalidResetEvent.into());
    }
    Ok(event)
}

fn authenticate(
    bytes: &[u8],
    identity: &PayloadIdentity,
    maximum_slices: u64,
) -> Result<(), OptimizerResetError> {
    let limit = super::state_payloads::MAXIMUM_MEMBER_BYTE_COUNT;
    let maps = kamerton_contracts::v1::consumed_versions::for_record(
        kamerton_contracts::v1::consumed_versions::RecordMeaning::NeuronResetEvent,
    )
    .and_then(|versions| versions.canonical_maps())
    .map_err(|_| OptimizerResetError::InvalidAuthority("event meanings"))?;
    let semantic_bytes = u64::try_from(maps.iter().map(Vec::len).sum::<usize>())
        .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
    // Preserve the original conservative scalar/slice ceilings and account for the new maps.
    // Clamp before multiplication; never allocate this model-derived admission bound.
    let maximum_bytes = (1536 + semantic_bytes + maximum_slices.min(limit / 512) * 512).min(limit);
    if identity.byte_count() > maximum_bytes {
        return Err(OptimizerStateCodecError::PayloadExtentOutOfBounds.into());
    }
    if u64::try_from(bytes.len()).map_err(|_| OptimizerResetError::ExtentUnrepresentable)?
        != identity.byte_count()
        || !sha256_hex_eq_constant_time(&sha256_hex(bytes), identity.sha256())
    {
        return Err(OptimizerStateCodecError::ResetEventAuthenticationFailed.into());
    }
    Ok(())
}

fn parse(bytes: &[u8], maximum_slices: u64) -> Result<ParsedEventFields, OptimizerResetError> {
    let maps = kamerton_contracts::v1::consumed_versions::for_record(
        kamerton_contracts::v1::consumed_versions::RecordMeaning::NeuronResetEvent,
    )
    .and_then(|versions| versions.canonical_maps())
    .map_err(|_| OptimizerResetError::InvalidAuthority("event meanings"))?;
    let mut cursor = OptimizerStateWireCursor::new(bytes)?;
    let action_identity_sha256 = identity(&mut cursor, b"{\"action_identity_sha256\":")?;
    cursor
        .expect(b",\"file_format_versions\":")
        .and_then(|_| cursor.expect(&maps[1]))
        .map_err(|_| OptimizerResetError::InvalidAuthority("event meanings"))?;
    let initialization_event_identity_sha256 =
        identity(&mut cursor, b",\"initialization_event_identity_sha256\":")?;
    cursor.expect(b",\"optimizer_variant\":")?;
    let variant = cursor.read_ascii_string()?;
    cursor.expect(b",\"parameter_seed\":")?;
    let parameter_seed = cursor.read_ascii_string()?.to_owned();
    let policy_identity_sha256 = policy(&mut cursor)?;
    let post_generation_ledger_sha256 = identity(
        &mut cursor,
        b",\"post_neuron_reset_generation_ledger_sha256\":",
    )?;
    let post_parameter_generation_id =
        identity(&mut cursor, b",\"post_parameter_generation_id\":")?;
    let pre_generation_ledger_sha256 = identity(
        &mut cursor,
        b",\"pre_neuron_reset_generation_ledger_sha256\":",
    )?;
    let pre_parameter_generation_id = identity(&mut cursor, b",\"pre_parameter_generation_id\":")?;
    cursor
        .expect(b",\"protocol_versions\":")
        .and_then(|_| cursor.expect(&maps[2]))
        .map_err(|_| OptimizerResetError::InvalidAuthority("event meanings"))?;
    cursor.expect(b",\"schema\":")?;
    let schema = cursor.read_ascii_string()?;
    cursor.expect(b",\"selected_slices\":[")?;
    let selected_slices = slices(&mut cursor, maximum_slices)?;
    cursor
        .expect(b"],\"spec_versions\":")
        .and_then(|_| cursor.expect(&maps[0]))
        .map_err(|_| OptimizerResetError::InvalidAuthority("event meanings"))?;
    cursor.expect(b"}")?;
    cursor.finish()?;
    let optimizer_variant = admit_header(variant, &parameter_seed, schema)?;
    Ok(ParsedEventFields {
        action_identity_sha256,
        initialization_event_identity_sha256,
        policy_identity_sha256,
        parameter_seed,
        optimizer_variant,
        selected_slices,
        pre_parameter_generation_id,
        post_parameter_generation_id,
        pre_generation_ledger_sha256,
        post_generation_ledger_sha256,
    })
}

fn identity(
    cursor: &mut OptimizerStateWireCursor<'_>,
    prefix: &[u8],
) -> Result<String, OptimizerResetError> {
    cursor.expect(prefix)?;
    Ok(cursor.read_sha256()?.to_owned())
}

fn admit_header(
    variant: &str,
    seed: &str,
    schema: &str,
) -> Result<OptimizerVariant, OptimizerResetError> {
    let valid_seed = seed.len() == 18
        && seed.starts_with("0x")
        && seed.as_bytes()[2..]
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte));
    if !valid_seed {
        return Err(OptimizerResetError::InvalidAuthority(
            "event parameter seed",
        ));
    }
    if schema != RESET_EVENT_SCHEMA {
        return Err(OptimizerResetError::InvalidAuthority("event schema"));
    }
    match variant {
        "adamw32" => Ok(OptimizerVariant::AdamW32),
        "hybrid_blockwise_adamw8bit" => Ok(OptimizerVariant::HybridBlockwiseAdamW8Bit),
        _ => Err(OptimizerResetError::InvalidAuthority(
            "event optimizer variant",
        )),
    }
}

fn policy(
    cursor: &mut OptimizerStateWireCursor<'_>,
) -> Result<Option<String>, OptimizerResetError> {
    cursor.expect(b",\"policy_identity_sha256\":")?;
    if cursor.next_is(b'n') {
        cursor.expect(b"null")?;
        Ok(None)
    } else {
        Ok(Some(cursor.read_sha256()?.to_owned()))
    }
}

fn slices(
    cursor: &mut OptimizerStateWireCursor<'_>,
    maximum: u64,
) -> Result<Vec<OptimizerResetEventSlice>, OptimizerResetError> {
    let mut values = Vec::new();
    while !cursor.next_is(b']') {
        if !values.is_empty() {
            cursor.expect(b",")?;
        }
        if values.len() as u64 >= maximum {
            return Err(OptimizerResetError::InvalidSelection);
        }
        values
            .try_reserve(1)
            .map_err(|_| OptimizerResetError::AllocationFailed)?;
        values.push(slice(cursor)?);
    }
    Ok(values)
}

fn slice(
    cursor: &mut OptimizerStateWireCursor<'_>,
) -> Result<OptimizerResetEventSlice, OptimizerResetError> {
    cursor.expect(b"{\"block_number\":")?;
    let block = cursor.read_quoted_u64(u64::MAX, false)?;
    cursor.expect(b",\"intermediate_index\":")?;
    let intermediate = cursor.read_quoted_u64(u64::MAX, false)?;
    cursor.expect(b",\"neuron_reset_generation\":")?;
    let generation = cursor.read_u32(u32::MAX)?;
    let down_projection_column_sha256 = identity(
        cursor,
        b",\"reset_slice_sha256\":{\"down_projection_column\":",
    )?;
    let gate_projection_row_sha256 = identity(cursor, b",\"gate_projection_row\":")?;
    let up_projection_row_sha256 = identity(cursor, b",\"up_projection_row\":")?;
    cursor.expect(b"},\"update_cohort_ordinal\":")?;
    let cohort = cursor.read_quoted_u64(u64::MAX, false)?;
    cursor.expect(b"}")?;
    Ok(OptimizerResetEventSlice::new(
        OptimizerResetSelection::new(
            OptimizerResetCoordinate::new(block, intermediate),
            cohort,
            generation,
        ),
        up_projection_row_sha256,
        gate_projection_row_sha256,
        down_projection_column_sha256,
    ))
}

fn validate_selection(
    layout: CohortLayout,
    slices: &[OptimizerResetEventSlice],
    pre_parameter_generation_id: &str,
    post_parameter_generation_id: &str,
) -> Result<(), OptimizerResetError> {
    if slices.is_empty()
        || !slices
            .windows(2)
            .all(|pair| pair[0].selection().coordinate() < pair[1].selection().coordinate())
    {
        return Err(OptimizerResetError::InvalidSelection);
    }
    for slice in slices {
        let selection = slice.selection();
        let coordinate = selection.coordinate();
        let ordinal = layout
            .intermediate_cohort_ordinal(coordinate.block_number(), coordinate.intermediate_index())
            .map_err(|_| OptimizerResetError::InvalidSelection)?;
        if ordinal != selection.update_cohort_ordinal()
            || !(1..=MAXIMUM_NEURON_RESET_GENERATION).contains(&selection.neuron_reset_generation())
        {
            return Err(OptimizerResetError::InvalidSelection);
        }
    }
    if pre_parameter_generation_id == post_parameter_generation_id {
        return Err(OptimizerResetError::InvalidAuthority(
            "event generation did not advance",
        ));
    }
    Ok(())
}

fn event_encoding_error(error: OptimizerResetError) -> OptimizerResetError {
    match error {
        OptimizerResetError::OptimizerState(OptimizerStateCodecError::InvalidDescriptor) => {
            OptimizerStateCodecError::InvalidResetEvent.into()
        }
        other => other,
    }
}
