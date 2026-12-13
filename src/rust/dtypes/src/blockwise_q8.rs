//! Backend-free OPT-STATE-001 blockwise-q8 representation and transcode leaf.
//!
//! Exact codebook bytes, persisted representation validation and host logical decoding are shared.
//! Device arithmetic and optimizer updates remain engine-owned.

use core::fmt;

/// Fixed logical element count in one complete blockwise-q8 block.
pub const BLOCKWISE_Q8_BLOCK_SIZE: usize = 256;
/// Exact little-endian payload byte count of either 256-entry binary32 codebook.
pub const BLOCKWISE_Q8_CODEBOOK_BYTE_COUNT: usize = 256 * size_of::<f32>();
/// Protected signed-first-moment codebook payload identity.
pub const SIGNED_Q8_CODEBOOK_SHA256: &str =
    "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c";
/// Protected unsigned-second-moment codebook payload identity.
pub const UNSIGNED_Q8_CODEBOOK_SHA256: &str =
    "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821";

const ENTRY_COUNT: usize = 256;
const SIGN_BIT: u32 = 1 << 31;
/// OPT-STATE-001: code 127 is the sole signed zero; both input zero signs map to it.
const SIGNED_ZERO_CODE: u8 = 127;
const UNSIGNED_ZERO_CODE: u8 = 0;

/// Closed persisted Adam moment roles selecting the signed or unsigned codebook.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockwiseQ8MomentKind {
    /// Signed first raw moment.
    First,
    /// Unsigned uncentered second raw moment.
    Second,
}

impl BlockwiseQ8MomentKind {
    /// Returns the protected identity of this role's reconstructed codebook payload.
    #[must_use]
    pub const fn codebook_payload_sha256(self) -> &'static str {
        match self {
            Self::First => SIGNED_Q8_CODEBOOK_SHA256,
            Self::Second => UNSIGNED_Q8_CODEBOOK_SHA256,
        }
    }

    /// Returns the canonical code for fresh state and zero-scale blocks: signed 127, unsigned 0.
    /// Unsigned code 0 is positive at scale one; only a zero scale or decode underflow yields zero.
    #[must_use]
    pub const fn zero_code(self) -> u8 {
        match self {
            Self::First => SIGNED_ZERO_CODE,
            Self::Second => UNSIGNED_ZERO_CODE,
        }
    }
}

/// One refusal from the backend-free blockwise-q8 representation leaf.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockwiseQ8CodecError {
    /// Source and destination extents disagree or are outside one legal block.
    InvalidBlockExtent,
    /// A required binary32 value is nonfinite.
    NonFiniteValue,
    /// A finite scale or logical moment violates its role-specific domain.
    InvalidValue,
}

impl fmt::Display for BlockwiseQ8CodecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockExtent => formatter.write_str("blockwise-q8 block extent is invalid"),
            Self::NonFiniteValue => formatter.write_str("blockwise-q8 value must be finite"),
            Self::InvalidValue => {
                formatter.write_str("blockwise-q8 value is outside its closed domain")
            }
        }
    }
}

impl std::error::Error for BlockwiseQ8CodecError {}

/// One refusal while decoding a complete blockwise-q8 moment tensor on the host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockwiseQ8ValuesDecodeError {
    /// Scale count disagrees with the block count implied by the code tensor length.
    ScaleCountMismatch,
    /// Host output buffer allocation failed.
    AllocationFailed,
    /// Block offset arithmetic overflowed host indexing bounds.
    IndexOverflow,
    /// One persisted block failed shared representation validation or decoding.
    Codec(BlockwiseQ8CodecError),
}

impl fmt::Display for BlockwiseQ8ValuesDecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScaleCountMismatch => {
                formatter.write_str("blockwise-q8 scale count disagrees with code extent")
            }
            Self::AllocationFailed => {
                formatter.write_str("blockwise-q8 host decode allocation failed")
            }
            Self::IndexOverflow => formatter.write_str("blockwise-q8 block offset overflowed"),
            Self::Codec(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for BlockwiseQ8ValuesDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Codec(error) => Some(error),
            Self::ScaleCountMismatch | Self::AllocationFailed | Self::IndexOverflow => None,
        }
    }
}

impl From<BlockwiseQ8CodecError> for BlockwiseQ8ValuesDecodeError {
    fn from(value: BlockwiseQ8CodecError) -> Self {
        Self::Codec(value)
    }
}

/// Reconstructs one exact protected little-endian binary32 codebook payload.
#[must_use]
pub fn reconstruct_blockwise_q8_codebook_payload(
    kind: BlockwiseQ8MomentKind,
) -> [u8; BLOCKWISE_Q8_CODEBOOK_BYTE_COUNT] {
    super::blockwise_q8_codebook::codebook_payload(kind)
}

/// Decodes one exact little-endian codebook payload into binary32 values.
#[must_use]
pub fn decode_blockwise_q8_codebook_payload(
    payload: &[u8; BLOCKWISE_Q8_CODEBOOK_BYTE_COUNT],
) -> [f32; ENTRY_COUNT] {
    let mut values = [0.0_f32; ENTRY_COUNT];
    for (index, value) in values.iter_mut().enumerate() {
        let offset = index * size_of::<f32>();
        *value = f32::from_bits(u32::from_le_bytes([
            payload[offset],
            payload[offset + 1],
            payload[offset + 2],
            payload[offset + 3],
        ]));
    }
    values
}

/// Validates one persisted code block and its binary32 scale.
///
/// # Errors
///
/// Returns a typed extent, finite-value, scale-domain, or canonical-endpoint refusal.
pub fn validate_blockwise_q8_block(
    kind: BlockwiseQ8MomentKind,
    codes: &[u8],
    scale: f32,
) -> Result<(), BlockwiseQ8CodecError> {
    require_block_extent(codes.len(), codes.len())?;
    if !scale.is_finite() {
        return Err(BlockwiseQ8CodecError::NonFiniteValue);
    }
    if scale.to_bits() & SIGN_BIT != 0 {
        return Err(BlockwiseQ8CodecError::InvalidValue);
    }
    let valid = if scale.to_bits() == 0 {
        codes.iter().all(|code| *code == kind.zero_code())
    } else {
        match kind {
            BlockwiseQ8MomentKind::First => codes.iter().any(|code| *code == 0 || *code == u8::MAX),
            BlockwiseQ8MomentKind::Second => codes.contains(&u8::MAX),
        }
    };
    if valid {
        Ok(())
    } else {
        Err(BlockwiseQ8CodecError::InvalidValue)
    }
}

/// Decodes one validated persisted block with one binary32 multiplication per value.
///
/// The caller supplies its authenticated exact codebook; this leaf never constructs engine state.
///
/// # Errors
///
/// Returns an extent or representation refusal before writing any destination value.
pub fn decode_blockwise_q8_moment_block(
    kind: BlockwiseQ8MomentKind,
    codebook: &[f32; ENTRY_COUNT],
    codes: &[u8],
    scale: f32,
    destination: &mut [f32],
) -> Result<(), BlockwiseQ8CodecError> {
    require_block_extent(codes.len(), destination.len())?;
    validate_blockwise_q8_block(kind, codes, scale)?;
    for (output, code) in destination.iter_mut().zip(codes) {
        *output = scale * codebook[usize::from(*code)];
    }
    Ok(())
}

/// Decodes all validated blocks of a persisted blockwise-q8 moment tensor into binary32 values.
///
/// The caller supplies its authenticated exact codebook; this leaf never constructs engine state.
///
/// # Errors
///
/// Returns a scale-count, allocation, index-overflow, or per-block codec refusal.
pub fn decode_blockwise_q8_moment_values(
    kind: BlockwiseQ8MomentKind,
    codebook: &[f32; ENTRY_COUNT],
    codes: &[u8],
    scales: &[f32],
) -> Result<Vec<f32>, BlockwiseQ8ValuesDecodeError> {
    if scales.len() != codes.len().div_ceil(BLOCKWISE_Q8_BLOCK_SIZE) {
        return Err(BlockwiseQ8ValuesDecodeError::ScaleCountMismatch);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(codes.len())
        .map_err(|_| BlockwiseQ8ValuesDecodeError::AllocationFailed)?;
    values.resize(codes.len(), 0.0);
    for (block_index, scale) in scales.iter().copied().enumerate() {
        let start = block_index
            .checked_mul(BLOCKWISE_Q8_BLOCK_SIZE)
            .ok_or(BlockwiseQ8ValuesDecodeError::IndexOverflow)?;
        let end = start
            .checked_add(BLOCKWISE_Q8_BLOCK_SIZE)
            .map(|end| end.min(codes.len()))
            .ok_or(BlockwiseQ8ValuesDecodeError::IndexOverflow)?;
        decode_blockwise_q8_moment_block(
            kind,
            codebook,
            &codes[start..end],
            scale,
            &mut values[start..end],
        )?;
    }
    Ok(values)
}

fn require_block_extent(source: usize, destination: usize) -> Result<(), BlockwiseQ8CodecError> {
    if source == 0 || source > BLOCKWISE_Q8_BLOCK_SIZE || source != destination {
        return Err(BlockwiseQ8CodecError::InvalidBlockExtent);
    }
    Ok(())
}

#[cfg(test)]
mod when_unsigned_codebook_is_used_tests;
