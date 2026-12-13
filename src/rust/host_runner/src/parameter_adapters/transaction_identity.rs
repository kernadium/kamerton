//! Exact length-framed private host transaction hashing; consumers authenticate all inputs.

use kamerton_cryptography::Sha256;
use kamerton_host_optimizer::OptimizerFreezeSelection;

/// Consumer-authenticated immutable phase identities, captured before compute conversion.
pub struct HostOptimizerPhaseIdentity<'identity> {
    /// Exact admitted configuration digest.
    pub configuration_sha256: &'identity str,
    /// Current transaction generation.
    pub parameter_generation_id: &'identity str,
    /// Independently computed current parameter byte fingerprint.
    pub parameter_fingerprint_sha256: &'identity str,
    /// Exact logical live optimizer-state fingerprint.
    pub optimizer_fingerprint: &'identity str,
    /// Raw input TensorPack byte count before compute rounding.
    pub input_byte_count: u64,
    /// Raw input TensorPack digest.
    pub input_sha256: &'identity str,
    /// Raw target TensorPack byte count before compute rounding.
    pub target_byte_count: u64,
    /// Raw target TensorPack digest.
    pub target_sha256: &'identity str,
}

/// Hashes an engine-private optimizer transaction without making an admission decision.
///
/// Length framing and field order preserve the moved rust_educational version-two derivation exactly;
/// engine identity is the only domain parameter. Callers retain model, phase, live-state,
/// initialization, freeze, and generation admission/refusal checks.
#[must_use]
pub fn optimizer_transaction_generation_sha256(
    engine_id: &str,
    phase: HostOptimizerPhaseIdentity<'_>,
    initialization_bytes: &[u8],
    freeze: &OptimizerFreezeSelection,
) -> String {
    let mut digest = Sha256::new();
    digest.update(format!("kamerton:{engine_id}:optimizer-transaction:1\0").as_bytes());
    for identity in [
        phase.configuration_sha256.as_bytes(),
        phase.parameter_generation_id.as_bytes(),
        phase.parameter_fingerprint_sha256.as_bytes(),
        phase.optimizer_fingerprint.as_bytes(),
        initialization_bytes,
    ] {
        append(&mut digest, identity);
    }
    for (byte_count, sha256) in [
        (phase.input_byte_count, phase.input_sha256),
        (phase.target_byte_count, phase.target_sha256),
    ] {
        digest.update(&byte_count.to_le_bytes());
        append(&mut digest, sha256.as_bytes());
    }
    digest.update(&(freeze.frozen_cohort_ordinals().len() as u64).to_le_bytes());
    for ordinal in freeze.frozen_cohort_ordinals() {
        digest.update(&ordinal.to_le_bytes());
    }
    digest.finalize_hex()
}

fn append(digest: &mut Sha256, value: &[u8]) {
    digest.update(&(value.len() as u64).to_le_bytes());
    digest.update(value);
}
