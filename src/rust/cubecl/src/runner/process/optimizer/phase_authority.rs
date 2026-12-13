//! The runner-owned phase authority: the fresh generation one optimizer transaction mints.
//!
//! PROTOCOL-001 `parameter_generation_authority.phase_identity_projection` fixes equality
//! requirements, not a formula: the same composed transaction must mint the same generation
//! whatever its paths, request IDs, request hashes or step role spellings. rust_cubecl binds, in one
//! tagged SHA-256 with length-prefixed fields, the complete configuration (including optimizer,
//! workload and execution), the predecessor generation, the byte count and
//! SHA-256 of the original input and target artifacts, and the frozen cohort ordinals. The shape
//! is engine-private. Parameter/moment content is deliberately absent: exact content fingerprints
//! are independently recomputed and authenticated at external artifact boundaries, not substituted
//! by this freshness identity. The operation tag denotes one optimizer update regardless of verb.
//!
//! A reset transaction mints its post-reset generation the same way under a separate tag, from the
//! configuration, the source generation and fingerprint, the source state bytes, the record and
//! the selected coordinates. The action identity (the request_sha256) is not bound, so paths and
//! request IDs cannot change the generation of the same reset.

use kamerton_cryptography::Sha256;

use crate::CubeClParameterGenerationId;

use super::operation_failure::OperationFailure;

const DOMAIN: &[u8] = b"kamerton:rust_cubecl:optimizer-transaction:1\0";
const RESET_DOMAIN: &[u8] = b"kamerton:rust_cubecl:reset-transaction:1\0";

/// Everything one optimizer transaction's generation binds.
#[derive(Clone, Copy)]
pub(super) struct TransactionIdentity<'a> {
    pub(super) configuration_sha256: &'a str,
    pub(super) source_generation: &'a str,
    /// Byte count and SHA-256 of the original input artifact before any execution rounding.
    pub(super) input: (&'a str, &'a str),
    /// Byte count and SHA-256 of the original target artifact.
    pub(super) target: (&'a str, &'a str),
    pub(super) frozen_ordinals: &'a [u64],
}

/// Derives the fresh next generation of one transaction from its exact identities.
pub(super) fn next_generation(
    identity: &TransactionIdentity<'_>,
) -> Result<CubeClParameterGenerationId, OperationFailure> {
    let mut digest = Sha256::new();
    digest.update(DOMAIN);
    for field in [
        identity.configuration_sha256.as_bytes(),
        identity.source_generation.as_bytes(),
        identity.input.0.as_bytes(),
        identity.input.1.as_bytes(),
        identity.target.0.as_bytes(),
        identity.target.1.as_bytes(),
    ] {
        append(&mut digest, field);
    }
    let count = u64::try_from(identity.frozen_ordinals.len())
        .map_err(|_| OperationFailure::failed("freeze selection extent is unrepresentable"))?;
    digest.update(&count.to_le_bytes());
    for ordinal in identity.frozen_ordinals {
        digest.update(&ordinal.to_le_bytes());
    }
    CubeClParameterGenerationId::parse(&digest.finalize_hex())
        .ok_or_else(|| OperationFailure::failed("transaction generation is not a SHA-256"))
}

/// Everything one reset transaction's post-reset generation binds.
#[derive(Clone, Copy)]
pub(super) struct ResetTransaction<'a> {
    pub(super) configuration_sha256: &'a str,
    pub(super) source_generation: &'a str,
    pub(super) source_fingerprint: &'a str,
    /// Descriptor, state TensorPack and neuron reset ledger bytes, in that order.
    pub(super) source_state: [&'a [u8]; 3],
    pub(super) initialization_record: &'a [u8],
    /// Selected `(block_number, intermediate_index)` coordinates in selection order.
    pub(super) coordinates: &'a [(u64, u64)],
}

/// Derives the fresh post-reset generation of one reset transaction.
pub(super) fn post_reset_generation(
    identity: &ResetTransaction<'_>,
) -> Result<CubeClParameterGenerationId, OperationFailure> {
    let mut digest = Sha256::new();
    digest.update(RESET_DOMAIN);
    for field in [
        identity.configuration_sha256.as_bytes(),
        identity.source_generation.as_bytes(),
        identity.source_fingerprint.as_bytes(),
        identity.source_state[0],
        identity.source_state[1],
        identity.source_state[2],
        identity.initialization_record,
    ] {
        append(&mut digest, field);
    }
    let count = u64::try_from(identity.coordinates.len())
        .map_err(|_| OperationFailure::failed("reset selection extent is unrepresentable"))?;
    digest.update(&count.to_le_bytes());
    for (block_number, intermediate_index) in identity.coordinates {
        digest.update(&block_number.to_le_bytes());
        digest.update(&intermediate_index.to_le_bytes());
    }
    CubeClParameterGenerationId::parse(&digest.finalize_hex())
        .ok_or_else(|| OperationFailure::failed("reset generation is not a SHA-256"))
}

fn append(digest: &mut Sha256, field: &[u8]) {
    digest.update(&(field.len() as u64).to_le_bytes());
    digest.update(field);
}
