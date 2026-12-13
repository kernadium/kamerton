//! Shared immutable optimizer reset event, metadata, and publication evidence.

use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::{
    OptimizerResetAuthorityValues, OptimizerResetEvent as SharedResetEvent,
    OptimizerResetEventSlice, OptimizerResetEventValues, encode_optimizer_reset_event,
    optimizer_reset_slice_sha256,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex};

use super::ResetFailureKind;
use super::material::AuthenticatedResetSlice;

/// Complete immutable evidence for one optimizer reset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetEvent {
    representation: SharedResetEvent,
    optimizer_variant: OptimizerVariant,
}

impl OptimizerResetEvent {
    /// Wraps one validated shared event representation with its closed optimizer variant.
    #[must_use]
    pub const fn from_representation(
        representation: SharedResetEvent,
        optimizer_variant: OptimizerVariant,
    ) -> Self {
        Self {
            representation,
            optimizer_variant,
        }
    }

    /// Returns the underlying validated shared reset-event representation.
    #[must_use]
    pub const fn representation(&self) -> &SharedResetEvent {
        &self.representation
    }

    /// Returns the explicit action identity.
    #[must_use]
    pub fn action_identity_sha256(&self) -> &str {
        self.representation.action_identity_sha256()
    }

    /// Returns the initialization lineage identity.
    #[must_use]
    pub fn initialization_event_identity_sha256(&self) -> &str {
        self.representation.initialization_event_identity_sha256()
    }

    /// Returns the optional policy identity.
    #[must_use]
    pub fn policy_identity_sha256(&self) -> Option<&str> {
        self.representation.policy_identity_sha256()
    }

    /// Returns the frozen hexadecimal parameter seed.
    #[must_use]
    pub fn parameter_seed(&self) -> &str {
        self.representation.parameter_seed()
    }

    /// Returns the closed optimizer variant.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Returns canonical block-major selected slices.
    #[must_use]
    pub fn selected_slices(&self) -> &[OptimizerResetEventSlice] {
        self.representation.selected_slices()
    }

    /// Returns the pre-reset parameter generation.
    #[must_use]
    pub fn pre_parameter_generation_id(&self) -> &str {
        self.representation.pre_parameter_generation_id()
    }

    /// Returns the post-reset parameter generation.
    #[must_use]
    pub fn post_parameter_generation_id(&self) -> &str {
        self.representation.post_parameter_generation_id()
    }

    /// Returns the pre-reset ledger identity.
    #[must_use]
    pub fn pre_generation_ledger_sha256(&self) -> &str {
        self.representation.pre_generation_ledger_sha256()
    }

    /// Returns the post-reset ledger identity.
    #[must_use]
    pub fn post_generation_ledger_sha256(&self) -> &str {
        self.representation.post_generation_ledger_sha256()
    }
}

/// Authenticated plan authority metadata bound into a completed reset event.
pub struct OptimizerResetMetadata {
    /// Parameter generation before reset.
    pub current_generation: String,
    /// Reset-continuity ledger identity before reset.
    pub prior_ledger_sha256: String,
    /// Explicit reset-action identity.
    pub action_identity_sha256: String,
    /// Initialization event anchoring continuity.
    pub initialization_event_identity_sha256: String,
    /// Optional external reset-policy identity.
    pub policy_identity_sha256: Option<String>,
    /// Exact fixed-width hexadecimal parameter seed.
    pub parameter_seed_identity: String,
}

impl OptimizerResetMetadata {
    /// Captures immutable authority metadata for one validated reset transaction.
    #[must_use]
    pub fn from_authorities(
        authorities: OptimizerResetAuthorityValues<'_>,
        current_generation: String,
    ) -> Self {
        Self {
            current_generation,
            prior_ledger_sha256: authorities.generation_ledger_sha256.to_owned(),
            action_identity_sha256: authorities.action_identity_sha256.to_owned(),
            initialization_event_identity_sha256: authorities
                .initialization_event_identity_sha256
                .to_owned(),
            policy_identity_sha256: authorities.policy_identity_sha256.map(str::to_owned),
            parameter_seed_identity: authorities.parameter_seed_identity.to_owned(),
        }
    }

    /// Borrows metadata and ledger identity into contract-level event field values.
    #[must_use]
    pub fn event_values<'values>(
        &'values self,
        optimizer_variant: OptimizerVariant,
        post_parameter_generation_id: &'values str,
        post_generation_ledger_sha256: &'values str,
    ) -> OptimizerResetEventValues<'values> {
        OptimizerResetEventValues {
            action_identity_sha256: &self.action_identity_sha256,
            initialization_event_identity_sha256: &self.initialization_event_identity_sha256,
            policy_identity_sha256: self.policy_identity_sha256.as_deref(),
            parameter_seed: &self.parameter_seed_identity,
            optimizer_variant_identifier: optimizer_variant.identifier(),
            pre_parameter_generation_id: &self.current_generation,
            post_parameter_generation_id,
            pre_generation_ledger_sha256: &self.prior_ledger_sha256,
            post_generation_ledger_sha256,
        }
    }
}

/// Complete optimizer-owned continuity and event publication candidate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetPublication<Ledger> {
    pub(crate) ledger: Ledger,
    pub(crate) ledger_payload: Vec<u8>,
    pub(crate) ledger_sha256: String,
    pub(crate) event: OptimizerResetEvent,
    pub(crate) event_payload: Vec<u8>,
    pub(crate) event_sha256: String,
}

impl<Ledger> OptimizerResetPublication<Ledger> {
    /// Returns the advanced immutable neuron reset ledger.
    #[must_use]
    pub const fn neuron_reset_ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Returns exact canonical advanced-ledger bytes.
    #[must_use]
    pub fn generation_ledger_payload(&self) -> &[u8] {
        &self.ledger_payload
    }

    /// Returns the lowercase SHA-256 of the advanced-ledger bytes.
    #[must_use]
    pub fn generation_ledger_sha256(&self) -> &str {
        &self.ledger_sha256
    }

    /// Returns the complete immutable neuron reset event.
    #[must_use]
    pub const fn event(&self) -> &OptimizerResetEvent {
        &self.event
    }

    /// Returns exact canonical neuron-reset-event bytes.
    #[must_use]
    pub fn event_payload(&self) -> &[u8] {
        &self.event_payload
    }

    /// Returns the lowercase SHA-256 of the neuron-reset-event bytes.
    #[must_use]
    pub fn event_sha256(&self) -> &str {
        &self.event_sha256
    }
}

/// Hashes authenticated parameter reset slices into immutable event slice records.
///
/// # Errors
///
/// Refuses candidate slice vector allocation failure.
pub fn build_reset_slices(
    slices: &[AuthenticatedResetSlice],
) -> Result<Vec<OptimizerResetEventSlice>, ResetFailureKind> {
    let mut selected_slices = Vec::new();
    selected_slices
        .try_reserve_exact(slices.len())
        .map_err(|_| ResetFailureKind::AllocationFailed)?;
    for slice in slices {
        selected_slices.push(OptimizerResetEventSlice::new(
            slice.selection.clone(),
            optimizer_reset_slice_sha256(&slice.up_projection_name, &slice.up_projection_row),
            optimizer_reset_slice_sha256(&slice.gate_projection_name, &slice.gate_projection_row),
            optimizer_reset_slice_sha256(
                &slice.down_projection_name,
                &slice.down_projection_column,
            ),
        ));
    }
    Ok(selected_slices)
}

/// Validates `next_generation`, seals and encodes the reset event, and returns complete evidence.
///
/// # Errors
///
/// Refuses invalid or unchanged generations, malformed event authorities, or allocation failure.
pub fn publish_reset_event<Ledger>(
    ledger: Ledger,
    ledger_payload: Vec<u8>,
    ledger_sha256: String,
    metadata: &OptimizerResetMetadata,
    selected_slices: Vec<OptimizerResetEventSlice>,
    optimizer_variant: OptimizerVariant,
    next_generation: &str,
) -> Result<OptimizerResetPublication<Ledger>, ResetFailureKind> {
    if !is_lowercase_sha256_hex(next_generation) {
        return Err(ResetFailureKind::InvalidAuthority(
            "next parameter generation",
        ));
    }
    if next_generation == metadata.current_generation {
        return Err(ResetFailureKind::ParameterGenerationUnchanged);
    }
    let representation = SharedResetEvent::new(
        metadata.event_values(optimizer_variant, next_generation, &ledger_sha256),
        selected_slices,
    )?;
    let event = OptimizerResetEvent::from_representation(representation, optimizer_variant);
    let event_payload = encode_optimizer_reset_event(event.representation())?;
    let event_sha256 = sha256_hex(&event_payload);
    Ok(OptimizerResetPublication {
        ledger,
        ledger_payload,
        ledger_sha256,
        event,
        event_payload,
        event_sha256,
    })
}

/// Verifies that an observed parameter generation matches the expected identity.
///
/// # Errors
///
/// Refuses an authority mismatch labeled with `role`.
pub fn require_parameter_generation(
    actual: &str,
    expected: &str,
    role: &'static str,
) -> Result<(), ResetFailureKind> {
    if actual != expected {
        return Err(ResetFailureKind::InvalidAuthority(role));
    }
    Ok(())
}

/// Authenticated metadata, advanced ledger, and decoded slices required to publish one reset event.
pub struct ResetEvidencePlan<Ledger> {
    /// Authority metadata bound into the reset event.
    pub metadata: OptimizerResetMetadata,
    /// Post-reset neuron reset generation ledger.
    pub advanced_ledger: Ledger,
    /// Authenticated decoded reset slices.
    pub slices: Vec<AuthenticatedResetSlice>,
}

impl<Ledger> ResetEvidencePlan<Ledger> {
    /// Completes canonical event construction and digest calculation for `ledger_payload`.
    ///
    /// # Errors
    ///
    /// Refuses invalid or unchanged generations, malformed event authorities, or allocation failure.
    pub fn complete(
        self,
        ledger_payload: Vec<u8>,
        optimizer_variant: OptimizerVariant,
        next_generation: &str,
    ) -> Result<OptimizerResetPublication<Ledger>, ResetFailureKind> {
        let ledger_sha256 = sha256_hex(&ledger_payload);
        let selected_slices = build_reset_slices(&self.slices)?;
        publish_reset_event(
            self.advanced_ledger,
            ledger_payload,
            ledger_sha256,
            &self.metadata,
            selected_slices,
            optimizer_variant,
            next_generation,
        )
    }
}
