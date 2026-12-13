//! Capabilities (`capabilities`): evidence, its verification and the declared training residency.

pub(super) mod capability_evidence;
pub(super) mod capability_evidence_shape_verification;
#[cfg(test)]
pub(super) mod capability_evidence_test_support;
pub(super) mod capability_evidence_verification;
pub(super) mod capability_result;
pub(super) mod capability_strict_scalar;
pub(super) mod resident_observation;
pub(super) mod training_state_residency;
#[cfg(test)]
pub(super) mod when_capability_evidence_denominator_is_verified_tests;
#[cfg(test)]
pub(super) mod when_capability_evidence_is_verified_tests;
#[cfg(test)]
pub(super) mod when_strict_scalar_evidence_is_bound_tests;
