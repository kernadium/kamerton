//! Private exact logical RAM-state identity, not an artifact encoding or public generation law.

use crate::{OptimizerMomentStorage, OptimizerStateAndLedger};
use kamerton_cryptography::Sha256;

/// Hashes logical live state under the consumer's engine-private domain.
///
/// This is not a persisted artifact encoding or a shared generation admission law.
pub fn live_state_fingerprint(engine_id: &str, value: &OptimizerStateAndLedger) -> String {
    let state = value.optimizer_state();
    let mut digest = Sha256::new();
    digest.update(format!("kamerton:{engine_id}:live-optimizer:1\0").as_bytes());
    append(
        &mut digest,
        state.optimizer_variant().identifier().as_bytes(),
    );
    append(&mut digest, state.parameter_generation_id().as_bytes());
    digest.update(&(state.parameter_states().len() as u64).to_le_bytes());
    for parameter in state.parameter_states() {
        append(&mut digest, parameter.canonical_name().as_bytes());
        let dimensions = parameter.shape().dimensions();
        digest.update(&(dimensions.len() as u64).to_le_bytes());
        for dimension in dimensions {
            digest.update(&dimension.to_le_bytes());
        }
        moment(&mut digest, parameter.first_moment());
        moment(&mut digest, parameter.second_moment());
    }
    let ages = state.cohort_ages();
    floats(&mut digest, ages.first_beta_product());
    floats(&mut digest, ages.second_beta_product());
    digest.update(&ages.update_count().to_le_bytes());
    let ledger = value.neuron_reset_generation_ledger();
    append(
        &mut digest,
        ledger.initialization_event_identity_sha256().as_bytes(),
    );
    digest.update(&(ledger.entries().len() as u64).to_le_bytes());
    for entry in ledger.entries() {
        digest.update(&entry.block_number().to_le_bytes());
        digest.update(&entry.intermediate_index().to_le_bytes());
        digest.update(&entry.neuron_reset_generation().to_le_bytes());
    }
    // Persistence descriptors are admission receipts, not logical numeric state. Their inclusion
    // would change a generation merely because the identical state was dumped and resumed.
    digest.finalize_hex()
}

fn moment(digest: &mut Sha256, value: &OptimizerMomentStorage) {
    if let Some(values) = value.binary32_values() {
        digest.update(b"fp32\0");
        floats(digest, values);
    } else {
        digest.update(b"q8\0");
        let kind = match value.blockwise_q8_moment_kind() {
            Some(crate::OptimizerMomentKind::First) => 1,
            Some(crate::OptimizerMomentKind::Second) => 2,
            None => 0,
        };
        digest.update(&[kind]);
        append(digest, value.blockwise_q8_codes().unwrap_or_default());
        floats(digest, value.blockwise_q8_scales().unwrap_or_default());
    }
}

fn floats(digest: &mut Sha256, values: &[f32]) {
    digest.update(&(values.len() as u64).to_le_bytes());
    for value in values {
        digest.update(&value.to_bits().to_le_bytes());
    }
}

fn append(digest: &mut Sha256, bytes: &[u8]) {
    digest.update(&(bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
}
