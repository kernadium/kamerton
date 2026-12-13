//! Engine-owned assessment and route adaptation over shared scalar-evidence framing.

use super::capability_result::CapabilityProductError;
use crate::engine::CubeClCapabilitySnapshot;
use kamerton_contracts::v1::{CapabilityPredicateRegistration, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::strict_scalar_assessment as framing;

fn runtime_identity() -> String {
    format!(
        "{}|{}",
        env!("KAMERTON_RUST_COMPILER_VERSION"),
        env!("KAMERTON_RUST_TARGET_TRIPLE")
    )
}

fn witnesses(
    snapshot: &CubeClCapabilitySnapshot,
) -> Result<[(u64, u64); 25], CapabilityProductError> {
    Ok(snapshot
        .strict_scalar_assessment()
        .map_err(|_| CapabilityProductError)?
        .witnesses()
        .map(|row| (row.expected_bits, row.observed_bits)))
}

pub(super) fn binding_preimage(
    snapshot: &CubeClCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<u8>, CapabilityProductError> {
    framing::binding_preimage(
        &witnesses(snapshot)?,
        snapshot.strict_scalar_semantics_supported(),
        &runtime_identity(),
        registration,
    )
    .map_err(|_| CapabilityProductError)
}

pub(super) fn identity(
    snapshot: &CubeClCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<String, CapabilityProductError> {
    Ok(sha256_hex(&binding_preimage(snapshot, registration)?))
}

pub(super) fn fields(
    snapshot: &CubeClCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<(&'static str, ProtocolJsonValue)>, CapabilityProductError> {
    framing::fields(
        &witnesses(snapshot)?,
        snapshot.strict_scalar_semantics_supported(),
        &runtime_identity(),
        registration,
    )
    .map_err(|_| CapabilityProductError)
}

pub(super) fn matches(
    evidence: &ProtocolJsonValue,
    snapshot: &CubeClCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> bool {
    fields(snapshot, registration)
        .is_ok_and(|expected| framing::matches_fields(evidence, &expected))
}
