//! Exact retained dynamic-map words and authentication of both persisted q8 codebooks.

use std::sync::OnceLock;

use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, SIGNED_Q8_CODEBOOK_SHA256, UNSIGNED_Q8_CODEBOOK_SHA256,
    decode_blockwise_q8_codebook_payload, reconstruct_blockwise_q8_codebook_payload,
};

use super::{OptimizerMomentKind, OptimizerStateCodecError};

const ENTRY_COUNT: usize = 256;
pub(super) const SIGNED_ZERO_CODE: u8 = 127;
pub(super) const UNSIGNED_ZERO_CODE: u8 = 0;
static AUTHENTICATED_CODEBOOKS: OnceLock<
    Result<AuthenticatedQ8Codebooks, OptimizerStateCodecError>,
> = OnceLock::new();

pub(super) fn authenticate_q8_codebooks() -> Result<(), OptimizerStateCodecError> {
    authenticated_codebook(OptimizerMomentKind::First).map(|_| ())
}

pub(super) fn authenticated_codebook(
    kind: OptimizerMomentKind,
) -> Result<&'static [f32; ENTRY_COUNT], OptimizerStateCodecError> {
    authenticated_q8_codebook(match kind {
        OptimizerMomentKind::First => BlockwiseQ8MomentKind::First,
        OptimizerMomentKind::Second => BlockwiseQ8MomentKind::Second,
    })
}

/// Returns the cached, SHA-256-authenticated binary32 codebook for one blockwise-q8 moment role.
///
/// # Errors
///
/// Returns [`OptimizerStateCodecError::Q8CodebookAuthenticationFailed`] if either protected
/// codebook payload digest disagrees with OPT-STATE-001.
pub fn authenticated_q8_codebook(
    kind: BlockwiseQ8MomentKind,
) -> Result<&'static [f32; ENTRY_COUNT], OptimizerStateCodecError> {
    let codebooks = match AUTHENTICATED_CODEBOOKS.get_or_init(load_authenticated_codebooks) {
        Ok(codebooks) => codebooks,
        Err(error) => return Err(error.clone()),
    };
    Ok(match kind {
        BlockwiseQ8MomentKind::First => &codebooks.signed,
        BlockwiseQ8MomentKind::Second => &codebooks.unsigned,
    })
}

struct AuthenticatedQ8Codebooks {
    signed: [f32; ENTRY_COUNT],
    unsigned: [f32; ENTRY_COUNT],
}

fn load_authenticated_codebooks() -> Result<AuthenticatedQ8Codebooks, OptimizerStateCodecError> {
    let signed = reconstruct_blockwise_q8_codebook_payload(BlockwiseQ8MomentKind::First);
    let unsigned = reconstruct_blockwise_q8_codebook_payload(BlockwiseQ8MomentKind::Second);
    let signed_digest = sha256_hex(&signed);
    let unsigned_digest = sha256_hex(&unsigned);
    if !sha256_hex_eq_constant_time(&signed_digest, SIGNED_Q8_CODEBOOK_SHA256)
        || !sha256_hex_eq_constant_time(&unsigned_digest, UNSIGNED_Q8_CODEBOOK_SHA256)
    {
        return Err(OptimizerStateCodecError::Q8CodebookAuthenticationFailed);
    }
    Ok(AuthenticatedQ8Codebooks {
        signed: decode_blockwise_q8_codebook_payload(&signed),
        unsigned: decode_blockwise_q8_codebook_payload(&unsigned),
    })
}
