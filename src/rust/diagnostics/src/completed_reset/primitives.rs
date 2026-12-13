//! Small exact primitives shared by completed-reset proof stages.

use kamerton_cryptography::{Sha256, is_lowercase_sha256_hex, sha256_hex};

use crate::DiagnosticError;
use kamerton_configuration::{
    GraphParameterRole, ModelConfiguration, OptimizerVariant, ParameterKind,
    ParameterShapeDescriptor,
};

use super::{
    CompletedResetBinary32Payload, CompletedResetBytePayload, CompletedResetEventSliceSnapshot,
    CompletedResetValidationRule,
};

pub(super) const BINARY32_REPRESENTATION: &str = "binary32";
pub(super) const BLOCKWISE_Q8_REPRESENTATION: &str = "blockwise_q8";
pub(super) const BLOCKWISE_Q8_BLOCK_SIZE: u64 = 256;
pub(super) const BLOCKWISE_Q8_ELEMENT_THRESHOLD: u64 = 4096;
pub(super) const MAXIMUM_RESET_GENERATION: u32 = 30_023_997;

pub(super) const fn failure(rule: CompletedResetValidationRule) -> DiagnosticError {
    DiagnosticError::CompletedResetValidation(rule)
}

pub(super) fn require_binary32_payload(
    payload: &CompletedResetBinary32Payload,
    expected_count: usize,
    rule: CompletedResetValidationRule,
) -> Result<(), DiagnosticError> {
    if payload.bits().len() != expected_count || hash_binary32(payload.bits()) != payload.sha256() {
        return Err(failure(rule));
    }
    Ok(())
}

pub(super) fn require_byte_payload(
    payload: &CompletedResetBytePayload,
    expected_count: usize,
    rule: CompletedResetValidationRule,
) -> Result<(), DiagnosticError> {
    if payload.bytes().len() != expected_count || sha256_hex(payload.bytes()) != payload.sha256() {
        return Err(failure(rule));
    }
    Ok(())
}

pub(super) fn hash_binary32(bits: &[u32]) -> String {
    let mut digest = Sha256::new();
    for value in bits {
        digest.update(&value.to_le_bytes());
    }
    digest.finalize_hex()
}

pub(super) fn require_finite(
    bits: &[u32],
    require_nonnegative: bool,
) -> Result<(), DiagnosticError> {
    let invalid = bits.iter().copied().any(|word| {
        let value = f32::from_bits(word);
        !value.is_finite() || (require_nonnegative && value < 0.0)
    });
    if invalid {
        return Err(failure(CompletedResetValidationRule::SnapshotFiniteDomain));
    }
    Ok(())
}

pub(super) fn expected_representation(
    optimizer_variant: OptimizerVariant,
    descriptor: &ParameterShapeDescriptor,
) -> &'static str {
    let uses_q8 = optimizer_variant == OptimizerVariant::HybridBlockwiseAdamW8Bit
        && descriptor.kind() == ParameterKind::MatrixWeight
        && descriptor.shape().element_count() >= BLOCKWISE_Q8_ELEMENT_THRESHOLD;
    if uses_q8 {
        BLOCKWISE_Q8_REPRESENTATION
    } else {
        BINARY32_REPRESENTATION
    }
}

pub(super) fn expected_cohort_count(configuration: &ModelConfiguration) -> u64 {
    let model = configuration.model_width() as u64;
    let blocks = configuration.block_count() as u64;
    let intermediate = configuration.intermediate_width() as u64;
    let output = configuration.output_width() as u64;
    2 * model + blocks * (model + intermediate) + output
}

pub(super) fn intermediate_cohort_ordinal(
    configuration: &ModelConfiguration,
    block_number: u64,
    intermediate_index: u64,
) -> u64 {
    let model = configuration.model_width() as u64;
    model
        + block_number * (model + configuration.intermediate_width() as u64)
        + model
        + intermediate_index
}

pub(super) fn selected_elements(
    descriptor: &ParameterShapeDescriptor,
    slices: &[CompletedResetEventSliceSnapshot],
) -> Result<Vec<bool>, DiagnosticError> {
    let element_count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    let mut selected = vec![false; element_count];
    for slice in slices {
        mark_selected(descriptor, slice, &mut selected)?;
    }
    Ok(selected)
}

fn mark_selected(
    descriptor: &ParameterShapeDescriptor,
    slice: &CompletedResetEventSliceSnapshot,
    selected: &mut [bool],
) -> Result<(), DiagnosticError> {
    if descriptor.block_ordinal() != Some(slice.block_number()) {
        return Ok(());
    }
    match descriptor.graph_role() {
        GraphParameterRole::BlockUpProjectionWeight
        | GraphParameterRole::BlockGateProjectionWeight => mark_row(descriptor, slice, selected),
        GraphParameterRole::BlockDownProjectionWeight => mark_column(descriptor, slice, selected),
        _ => Ok(()),
    }
}

fn mark_row(
    descriptor: &ParameterShapeDescriptor,
    slice: &CompletedResetEventSliceSnapshot,
    selected: &mut [bool],
) -> Result<(), DiagnosticError> {
    let width = dimension(descriptor, 1)?;
    let row = usize::try_from(slice.intermediate_index())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    let start = row
        .checked_mul(width)
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))?;
    selected
        .get_mut(start..end)
        .ok_or_else(|| failure(CompletedResetValidationRule::EventSliceInventory))?
        .fill(true);
    Ok(())
}

fn mark_column(
    descriptor: &ParameterShapeDescriptor,
    slice: &CompletedResetEventSliceSnapshot,
    selected: &mut [bool],
) -> Result<(), DiagnosticError> {
    let rows = dimension(descriptor, 0)?;
    let columns = dimension(descriptor, 1)?;
    let column = usize::try_from(slice.intermediate_index())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    if column >= columns {
        return Err(failure(CompletedResetValidationRule::EventSliceInventory));
    }
    for row in 0..rows {
        selected[row * columns + column] = true;
    }
    Ok(())
}

pub(super) fn dimension(
    descriptor: &ParameterShapeDescriptor,
    axis: usize,
) -> Result<usize, DiagnosticError> {
    let value = descriptor
        .shape()
        .dimensions()
        .get(axis)
        .copied()
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotInventory))?;
    usize::try_from(value).map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))
}

pub(super) fn is_lower_sha256(value: &str) -> bool {
    is_lowercase_sha256_hex(value)
}
