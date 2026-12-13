//! Side-effect-free advisory reset-plan generation.

use kamerton_cryptography::is_lowercase_sha256_hex;

use super::{DiagnosticError, DiagnosticInspection, DiagnosticLevel};

/// Strong GRAPH-001 coordinate for one gated intermediate member.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DiagnosticNeuronCoordinate {
    block_number: u64,
    intermediate_index: u64,
}

impl DiagnosticNeuronCoordinate {
    /// Creates one nonnegative coordinate. Inspection membership supplies the upper bounds.
    #[must_use]
    pub const fn new(block_number: u64, intermediate_index: u64) -> Self {
        Self {
            block_number,
            intermediate_index,
        }
    }

    /// Returns the zero-based residual-block number.
    #[must_use]
    pub const fn block_number(self) -> u64 {
        self.block_number
    }

    /// Returns the zero-based gated-intermediate member index.
    #[must_use]
    pub const fn intermediate_index(self) -> u64 {
        self.intermediate_index
    }
}

/// Caller-owned policy boundary for advisory selection only.
///
/// A policy receives immutable diagnostic evidence. It supplies no reset material, generation,
/// transaction authority, or writable state; OPT-AGE-001 and PRNG-001 remain downstream laws.
pub trait DiagnosticResetPolicy {
    /// Returns the authenticated identity of the external policy.
    fn policy_identity_sha256(&self) -> &str;

    /// Selects zero or more inspected neuron coordinates without mutating the inspection.
    ///
    /// # Errors
    ///
    /// Returns a typed diagnostic refusal when the caller-owned policy cannot decide.
    fn select(
        &self,
        inspection: &DiagnosticInspection,
    ) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError>;
}

/// Borrowed inputs for one advisory reset-plan proposal.
pub struct DiagnosticResetPlanRequest<'input> {
    inspection: &'input DiagnosticInspection,
    policy: &'input dyn DiagnosticResetPolicy,
}

impl<'input> DiagnosticResetPlanRequest<'input> {
    /// Binds one authenticated inspection to one caller-owned policy.
    #[must_use]
    pub const fn new(
        inspection: &'input DiagnosticInspection,
        policy: &'input dyn DiagnosticResetPolicy,
    ) -> Self {
        Self { inspection, policy }
    }
}

/// Immutable, authenticated advisory selections for a later explicit reset transaction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiagnosticResetPlan {
    configuration_sha256: String,
    inspection_identity_sha256: String,
    policy_identity_sha256: String,
    selections: Box<[DiagnosticNeuronCoordinate]>,
}

impl DiagnosticResetPlan {
    /// Confirms that this value cannot authorize or execute a reset transaction.
    #[must_use]
    pub const fn advisory_only(&self) -> bool {
        true
    }

    /// Returns the configuration identity inherited from the inspection.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the exact diagnostic-inspection content identity.
    #[must_use]
    pub fn inspection_identity_sha256(&self) -> &str {
        &self.inspection_identity_sha256
    }

    /// Returns the authenticated external policy identity.
    #[must_use]
    pub fn policy_identity_sha256(&self) -> &str {
        &self.policy_identity_sha256
    }

    /// Returns canonical block-major selections through an immutable slice.
    #[must_use]
    pub fn selections(&self) -> &[DiagnosticNeuronCoordinate] {
        &self.selections
    }

    #[cfg(test)]
    pub(crate) fn authenticated_fixture(
        configuration_sha256: &str,
        inspection_identity_sha256: &str,
        policy_identity_sha256: &str,
        selections: &[DiagnosticNeuronCoordinate],
    ) -> Self {
        Self {
            configuration_sha256: configuration_sha256.to_owned(),
            inspection_identity_sha256: inspection_identity_sha256.to_owned(),
            policy_identity_sha256: policy_identity_sha256.to_owned(),
            selections: selections.into(),
        }
    }
}

pub(super) fn propose_reset_plan(
    request: DiagnosticResetPlanRequest<'_>,
) -> Result<DiagnosticResetPlan, DiagnosticError> {
    let policy_identity_sha256 = require_identity(
        request.policy.policy_identity_sha256(),
        "diagnostic reset policy",
    )?;
    let mut proposed = request.policy.select(request.inspection)?;
    let available = inspected_neurons(request.inspection)?;
    if proposed.len() > available.len() {
        return Err(DiagnosticError::ResetSelectionCountExceeded);
    }
    proposed.sort_unstable();
    validate_selections(&proposed, &available)?;
    let configuration_sha256 = require_identity(
        request.inspection.configuration_sha256(),
        "diagnostic reset-plan configuration",
    )?;
    let inspection_identity_sha256 = require_identity(
        request.inspection.inspection_identity_sha256(),
        "diagnostic reset-plan inspection",
    )?;
    Ok(DiagnosticResetPlan {
        configuration_sha256: configuration_sha256.to_owned(),
        inspection_identity_sha256: inspection_identity_sha256.to_owned(),
        policy_identity_sha256: policy_identity_sha256.to_owned(),
        selections: proposed.into_boxed_slice(),
    })
}

fn inspected_neurons(
    inspection: &DiagnosticInspection,
) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError> {
    let distinct_count = inspection
        .metrics()
        .iter()
        .filter(|metric| metric.subject_id().level() == DiagnosticLevel::PerNeuron)
        .map(|metric| metric.subject_id().canonical_identity())
        .fold((0_usize, None), |(count, previous), current| {
            (
                count + usize::from(previous != Some(current)),
                Some(current),
            )
        })
        .0;
    let mut available = Vec::new();
    available
        .try_reserve_exact(distinct_count)
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    for metric in inspection
        .metrics()
        .iter()
        .filter(|metric| metric.subject_id().level() == DiagnosticLevel::PerNeuron)
    {
        let subject = metric.subject_id();
        let member = subject
            .member_ordinal()
            .ok_or(DiagnosticError::InternalContract(
                "reset-plan neuron subject",
            ))?;
        let coordinate = DiagnosticNeuronCoordinate::new(subject.primary_ordinal(), member);
        if available.last() != Some(&coordinate) {
            available.push(coordinate);
        }
    }
    available.sort_unstable();
    available.dedup();
    Ok(available)
}

fn validate_selections(
    proposed: &[DiagnosticNeuronCoordinate],
    available: &[DiagnosticNeuronCoordinate],
) -> Result<(), DiagnosticError> {
    for (selection_index, coordinate) in proposed.iter().enumerate() {
        let duplicate = selection_index > 0 && proposed[selection_index - 1] == *coordinate;
        if duplicate || available.binary_search(coordinate).is_err() {
            return Err(DiagnosticError::InvalidResetSelection);
        }
    }
    Ok(())
}

fn require_identity<'identity>(
    identity: &'identity str,
    role: &'static str,
) -> Result<&'identity str, DiagnosticError> {
    if !is_lowercase_sha256_hex(identity) {
        return Err(DiagnosticError::InvalidIdentity(role));
    }
    Ok(identity)
}
