//! Payload construction and immutable snapshot replacement helpers.

use kamerton_cryptography::sha256_hex;

use super::super::{
    CompletedResetBinary32Payload, CompletedResetBytePayload, CompletedResetCohortSnapshot,
    CompletedResetEventFields, CompletedResetEventSliceSnapshot, CompletedResetEventSnapshot,
    CompletedResetLedgerSnapshot, CompletedResetParameterSnapshot, CompletedResetStateFields,
    CompletedResetStateSnapshot,
};

pub(crate) fn binary32_payload(bits: &[u32]) -> CompletedResetBinary32Payload {
    let mut bytes = Vec::with_capacity(bits.len() * 4);
    for value in bits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    CompletedResetBinary32Payload::new(bits, sha256_hex(&bytes))
}

pub(crate) fn byte_payload(bytes: &[u8]) -> CompletedResetBytePayload {
    CompletedResetBytePayload::new(bytes, sha256_hex(bytes))
}

pub(crate) fn replace_event(
    source: &CompletedResetStateSnapshot,
    event: Option<CompletedResetEventSnapshot>,
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        source.fields().clone(),
        source.parameters(),
        source.cohorts().clone(),
        source.ledger().clone(),
        event,
    )
}

pub(crate) fn replace_parameters(
    source: &CompletedResetStateSnapshot,
    parameters: &[CompletedResetParameterSnapshot],
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        source.fields().clone(),
        parameters,
        source.cohorts().clone(),
        source.ledger().clone(),
        source.last_reset_event().cloned(),
    )
}

pub(crate) fn replace_parameter(
    source: &CompletedResetStateSnapshot,
    index: usize,
    parameter: CompletedResetParameterSnapshot,
) -> CompletedResetStateSnapshot {
    let mut parameters = source.parameters().to_vec();
    if let Some(destination) = parameters.get_mut(index) {
        *destination = parameter;
    }
    replace_parameters(source, &parameters)
}

pub(crate) fn rebuild_event(
    fields: CompletedResetEventFields,
    slices: &[CompletedResetEventSliceSnapshot],
    payload_marker: &[u8],
) -> CompletedResetEventSnapshot {
    CompletedResetEventSnapshot::new(fields, slices, byte_payload(payload_marker))
}

pub(crate) fn replace_cohorts(
    source: &CompletedResetStateSnapshot,
    cohorts: CompletedResetCohortSnapshot,
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        source.fields().clone(),
        source.parameters(),
        cohorts,
        source.ledger().clone(),
        source.last_reset_event().cloned(),
    )
}

pub(crate) fn replace_ledger(
    source: &CompletedResetStateSnapshot,
    ledger: CompletedResetLedgerSnapshot,
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        source.fields().clone(),
        source.parameters(),
        source.cohorts().clone(),
        ledger,
        source.last_reset_event().cloned(),
    )
}

pub(crate) fn replace_state_fields(
    source: &CompletedResetStateSnapshot,
    fields: CompletedResetStateFields,
) -> CompletedResetStateSnapshot {
    CompletedResetStateSnapshot::new(
        fields,
        source.parameters(),
        source.cohorts().clone(),
        source.ledger().clone(),
        source.last_reset_event().cloned(),
    )
}
