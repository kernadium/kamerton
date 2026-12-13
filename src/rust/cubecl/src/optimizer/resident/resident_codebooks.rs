//! Optimizer-owned authentication and selection of the existing q8 codebooks.

use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, decode_blockwise_q8_codebook_payload,
    reconstruct_blockwise_q8_codebook_payload,
};

use super::OptimizerStepError;
use super::device_bindings::CodebookTensors;
use super::resident_device_port::ResidentOptimizerPort;

pub(crate) fn authenticated_codebooks<Port: ResidentOptimizerPort>(
    port: &Port,
) -> Result<CodebookTensors<Port::Buffer>, OptimizerStepError> {
    let signed = authenticated_codebook(BlockwiseQ8MomentKind::First)?;
    let unsigned = authenticated_codebook(BlockwiseQ8MomentKind::Second)?;
    Ok(CodebookTensors {
        signed: port.upload_binary32(&signed)?,
        unsigned: port.upload_binary32(&unsigned)?,
    })
}

fn authenticated_codebook(kind: BlockwiseQ8MomentKind) -> Result<[f32; 256], OptimizerStepError> {
    let payload = reconstruct_blockwise_q8_codebook_payload(kind);
    let digest = sha256_hex(&payload);
    if !sha256_hex_eq_constant_time(&digest, kind.codebook_payload_sha256()) {
        return Err(OptimizerStepError::Q8CodebookAuthenticationFailed);
    }
    Ok(decode_blockwise_q8_codebook_payload(&payload))
}
