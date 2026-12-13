//! Thin host adapter over shared framing of actual determinism observations.

pub use framing::{CapabilityProductError, KIND, matches_fields};
use kamerton_contracts::v1::{CapabilityPredicateRegistration, ProtocolJsonValue};
use kamerton_determinism::StrictScalarAssessment;
use kamerton_runner_support::strict_scalar_assessment as framing;

/// Frames actual ordered witnesses and the current compiled fixture identity.
///
/// # Errors
/// Refuses unrepresentable framing; the assessment already carries the complete typed battery.
pub fn binding_preimage(
    assessment: &StrictScalarAssessment,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<u8>, CapabilityProductError> {
    framing::binding_preimage(
        &witnesses(assessment),
        assessment.supported(),
        runtime_identity,
        registration,
    )
}

/// Hashes evidence from the actual assessment, not a requested execution mode.
///
/// # Errors
/// Refuses invalid witness framing.
pub fn identity(
    assessment: &StrictScalarAssessment,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<String, CapabilityProductError> {
    framing::identity(
        &witnesses(assessment),
        assessment.supported(),
        runtime_identity,
        registration,
    )
}

/// Projects actual scalar evidence without choosing or executing a route.
///
/// # Errors
/// Refuses invalid witness framing.
pub fn fields(
    assessment: &StrictScalarAssessment,
    runtime_identity: &str,
    registration: &CapabilityPredicateRegistration,
) -> Result<Vec<(&'static str, ProtocolJsonValue)>, CapabilityProductError> {
    framing::fields(
        &witnesses(assessment),
        assessment.supported(),
        runtime_identity,
        registration,
    )
}

fn witnesses(assessment: &StrictScalarAssessment) -> [(u64, u64); 25] {
    assessment
        .witnesses()
        .map(|row| (row.expected_bits, row.observed_bits))
}
