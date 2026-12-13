//! rust_cubecl admission over the Rust family's one reset-event grammar and writer.
//!
//! Shared parsing authenticates uniform semantic maps. rust_cubecl authenticates variant, values and
//! canonical roundtrip; no protected-file fingerprint is an admission requirement.

use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::{
    OptimizerResetEvent as SharedResetEvent, encode_optimizer_reset_event,
    parse_optimizer_reset_event,
};
use kamerton_host_optimizer::RESET_EVENT_SCHEMA;
use kamerton_host_optimizer::reset::ResetFailureKind;

use super::{OptimizerResetError, OptimizerResetEvent};

/// Decodes and authenticates one previously produced event under rust_cubecl's selected identities.
///
/// # Errors
///
/// Refuses a grammar, value, schema, semantic-map or canonical-form violation.
/// Unsupported or foreign record shapes are refused, never relabelled.
pub fn decode_reset_event(bytes: &[u8]) -> Result<OptimizerResetEvent, OptimizerResetError> {
    let parsed =
        parse_optimizer_reset_event(bytes).map_err(OptimizerResetError::InvalidAuthority)?;
    if parsed.schema != RESET_EVENT_SCHEMA {
        return Err(OptimizerResetError::InvalidAuthority("reset event schema"));
    }
    let optimizer_variant = [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ]
    .into_iter()
    .find(|variant| variant.identifier() == parsed.values.optimizer_variant_identifier)
    .ok_or(OptimizerResetError::InvalidAuthority(
        "reset event optimizer variant",
    ))?;
    let representation = SharedResetEvent::new(parsed.values, parsed.selected_slices)
        .map_err(|_| OptimizerResetError::InvalidAuthority("reset event values"))?;
    let encoded = encode_optimizer_reset_event(&representation).map_err(ResetFailureKind::from)?;
    if encoded != bytes {
        return Err(OptimizerResetError::InvalidAuthority(
            "reset event is not canonical",
        ));
    }
    Ok(OptimizerResetEvent::from_representation(
        representation,
        optimizer_variant,
    ))
}
