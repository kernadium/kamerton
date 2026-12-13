//! rust_burn-local reset transaction identity, never a parameter-content fingerprint.

use super::{OptimizerResetError, OptimizerResetPlan};
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, encode_neuron_reset_generation_ledger,
    snapshot_json::{object, string},
};
use kamerton_cryptography::sha256_hex;

#[cfg(test)]
#[path = "generation/tests.rs"]
mod when_reset_generation_is_derived_tests;

pub(super) fn derive(
    plan: &OptimizerResetPlan,
    configuration: &str,
) -> Result<String, OptimizerResetError> {
    let ledger = encode_neuron_reset_generation_ledger(&plan.evidence.advanced_ledger)?;
    let metadata = &plan.evidence.metadata;
    let value = object(vec![
        ("domain", string("kamerton:burn:reset-generation:1")),
        ("configuration", string(configuration)),
        ("source_generation", string(&metadata.current_generation)),
        ("prior_ledger", string(&metadata.prior_ledger_sha256)),
        ("next_ledger", string(sha256_hex(&ledger))),
        (
            "initialization",
            string(&metadata.initialization_event_identity_sha256),
        ),
        ("action", string(&metadata.action_identity_sha256)),
        (
            "policy",
            metadata
                .policy_identity_sha256
                .as_ref()
                .map_or(ProtocolJsonValue::Null, string),
        ),
        ("seed", string(&metadata.parameter_seed_identity)),
    ]);
    let bytes = canonicalize_protocol_json(&value)
        .map_err(|_| OptimizerResetError::InvalidAuthority("reset generation projection"))?;
    Ok(sha256_hex(&bytes))
}
