//! Bounded logical decode and canonical re-encode for one persisted q8 moment block.

use super::q8_codebook::{SIGNED_ZERO_CODE, UNSIGNED_ZERO_CODE, authenticated_codebook};
use super::state_validation::{validate_binary32_moment, validate_q8_blocks};
use super::{OptimizerMomentKind, OptimizerStateCodecError};

const BLOCK_SIZE: usize = 256;
const SIGN_BIT: u32 = 1 << 31;
const MAGNITUDE_MASK: u32 = SIGN_BIT - 1;

/// Decodes one authenticated tensor-local q8 block with one binary32 RNE multiplication.
pub fn decode_q8_moment_block(
    kind: OptimizerMomentKind,
    codes: &[u8],
    scale: f32,
    destination: &mut [f32],
) -> Result<(), OptimizerStateCodecError> {
    require_block_extent(codes.len(), destination.len())?;
    validate_q8_blocks(codes, &[scale], kind)?;
    let codebook = authenticated_codebook(kind)?;
    for (output, code) in destination.iter_mut().zip(codes) {
        *output = scale * codebook[usize::from(*code)];
    }
    Ok(())
}

/// Canonically encodes one finite tensor-local logical block and returns its positive scale.
pub fn encode_q8_moment_block(
    kind: OptimizerMomentKind,
    logical_moment: &[f32],
    destination_codes: &mut [u8],
) -> Result<f32, OptimizerStateCodecError> {
    require_block_extent(logical_moment.len(), destination_codes.len())?;
    validate_binary32_moment(logical_moment, kind)?;
    let codebook = authenticated_codebook(kind)?;
    let scale_bits = maximum_magnitude_bits(logical_moment);
    if scale_bits == 0 {
        destination_codes.fill(zero_code(kind));
        return Ok(0.0);
    }
    let scale = f32::from_bits(scale_bits);
    for (value, code) in logical_moment.iter().zip(destination_codes) {
        *code = encode_value(*value, scale, kind, codebook);
    }
    Ok(scale)
}

fn require_block_extent(source: usize, destination: usize) -> Result<(), OptimizerStateCodecError> {
    if source == 0 || source > BLOCK_SIZE || source != destination {
        return Err(OptimizerStateCodecError::StateRepresentationMismatch);
    }
    Ok(())
}

fn maximum_magnitude_bits(values: &[f32]) -> u32 {
    values
        .iter()
        .map(|value| value.to_bits() & MAGNITUDE_MASK)
        .fold(0, u32::max)
}

fn zero_code(kind: OptimizerMomentKind) -> u8 {
    match kind {
        OptimizerMomentKind::First => SIGNED_ZERO_CODE,
        OptimizerMomentKind::Second => UNSIGNED_ZERO_CODE,
    }
}

fn encode_value(value: f32, scale: f32, kind: OptimizerMomentKind, codebook: &[f32; 256]) -> u8 {
    let bits = value.to_bits();
    if kind == OptimizerMomentKind::First && bits & MAGNITUDE_MASK == 0 {
        return SIGNED_ZERO_CODE;
    }
    nearest_code(value / scale, codebook)
}

pub(super) fn nearest_code(value: f32, codebook: &[f32; 256]) -> u8 {
    let value = f64::from(value);
    let index = codebook.partition_point(|&candidate| f64::from(candidate) <= value);
    if index == 0 {
        return 0;
    }
    if index >= 256 {
        return 255;
    }
    let left = index - 1;
    let right = index;
    let left_distance = value - f64::from(codebook[left]);
    let right_distance = f64::from(codebook[right]) - value;
    if right_distance < left_distance {
        right as u8
    } else {
        left as u8
    }
}

#[cfg(test)]
mod when_zero_free_unsigned_state_is_used_tests;
