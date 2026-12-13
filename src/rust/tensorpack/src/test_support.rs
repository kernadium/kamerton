//! Shared `TensorPack` v1 known-answer constants and test-record builders for Rust crate tests.

use kamerton_contracts::v1::ElementDataType;

use crate::{TensorName, TensorPackError, TensorRecord};

/// Canonical SHA-256 hex digest of [`KNOWN_WIRE`].
pub const KNOWN_SHA256: &str = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01";

/// Independently frozen one-tensor `TENSORPACK-001` wire known-answer test bytes.
pub const KNOWN_WIRE: [u8; 131] = {
    const HEADER_AND_NAME: [u8; 73] = [
        0x6b, 0x61, 0x6d, 0x65, 0x72, 0x74, 0x6f, 0x6e, 0x5f, 0x74, 0x70, 0x6b, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xde, 0x07, 0x58, 0xcb,
        0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x61,
    ];
    let mut wire = [0_u8; 131];
    let mut index = 0;
    while index < HEADER_AND_NAME.len() {
        wire[index] = HEADER_AND_NAME[index];
        index += 1;
    }
    wire[128] = 0x00;
    wire[129] = 0x01;
    wire[130] = 0xff;
    wire
};

/// Builds a uniform `BFloat16` (when `mode == "bf16"`) or `Binary32` `TensorRecord` filled with
/// `value` for every element of `dimensions`.
///
/// When `mode == "bf16"`, `value` must be an exact finite bfloat16-representable binary32 constant
/// (its low 16 mantissa bits must be zero); inexact or non-finite values are refused rather than
/// silently truncated.
///
/// # Errors
///
/// Returns [`TensorPackError`] if `name`, `dimensions`, or payload validation fails, or
/// [`TensorPackError::InvalidFormat`] if `mode == "bf16"` and `value` is non-finite or inexact in
/// bfloat16.
pub fn filled_numeric_record(
    name: &str,
    dimensions: &[u64],
    mode: &str,
    value: f32,
) -> Result<TensorRecord, TensorPackError> {
    let bits = value.to_bits();
    let le_bytes = bits.to_le_bytes();
    let (dtype, element): (ElementDataType, &[u8]) = if mode == "bf16" {
        if !value.is_finite() || (bits & 0xFFFF) != 0 {
            return Err(TensorPackError::InvalidFormat {
                reason: "bf16 test fixture value must be an exact finite bfloat16 constant",
            });
        }
        (ElementDataType::BFloat16, &le_bytes[2..4])
    } else {
        (ElementDataType::Binary32, &le_bytes[..])
    };
    let count = dimensions
        .iter()
        .try_fold(1_usize, |acc, &dim| {
            usize::try_from(dim)
                .ok()
                .and_then(|dim| acc.checked_mul(dim))
        })
        .ok_or(TensorPackError::ElementCountOverflow)?;
    TensorRecord::new(
        TensorName::parse(name)?,
        dtype,
        dimensions.to_vec(),
        element.repeat(count),
    )
}
