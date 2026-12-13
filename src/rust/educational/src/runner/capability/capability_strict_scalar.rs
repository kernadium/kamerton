//! Engine-owned snapshot adaptation to the shared exact witness framing.

use super::capability_result::CapabilityProductError;
use crate::engine::EducationalCapabilitySnapshot;
use kamerton_contracts::v1::{CapabilityPredicateRegistration, ProtocolJsonValue};
use kamerton_host_runner::strict_scalar_assessment as shared;

pub(in crate::runner) const KIND: &str = shared::KIND;

fn runtime_identity() -> String {
    format!(
        "{}|{}",
        env!("KAMERTON_RUST_COMPILER_VERSION"),
        env!("KAMERTON_RUST_TARGET_TRIPLE")
    )
}

pub(in crate::runner) fn binding_preimage(
    snapshot: &EducationalCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<u8>, CapabilityProductError> {
    shared::binding_preimage(
        snapshot
            .strict_scalar_assessment()
            .map_err(|_| CapabilityProductError)?,
        &runtime_identity(),
        registration,
    )
    .map_err(|_| CapabilityProductError)
}

pub(in crate::runner) fn identity(
    snapshot: &EducationalCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<String, CapabilityProductError> {
    Ok(kamerton_cryptography::sha256_hex(&binding_preimage(
        snapshot,
        registration,
    )?))
}

pub(in crate::runner) fn fields(
    snapshot: &EducationalCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<(&'static str, ProtocolJsonValue)>, CapabilityProductError> {
    shared::fields(
        snapshot
            .strict_scalar_assessment()
            .map_err(|_| CapabilityProductError)?,
        &runtime_identity(),
        registration,
    )
    .map_err(|_| CapabilityProductError)
}

pub(in crate::runner) fn matches(
    evidence: &ProtocolJsonValue,
    snapshot: &EducationalCapabilitySnapshot,
    registration: &CapabilityPredicateRegistration,
) -> bool {
    fields(snapshot, registration).is_ok_and(|expected| shared::matches_fields(evidence, &expected))
}
