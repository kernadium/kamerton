//! Stable closed refusal identities for completed-reset validation.

/// Closed rule identifying the first failed completed-reset proof obligation.
#[repr(usize)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CompletedResetValidationRule {
    /// The request or a dependency returned unauthenticated input.
    InputAuthentication,
    /// A snapshot source or its top-level authority fields are invalid.
    SnapshotAuthority,
    /// A snapshot parameter inventory disagrees with GRAPH-001.
    SnapshotInventory,
    /// An optimizer moment uses a representation not admitted by OPT-STATE-001.
    SnapshotRepresentation,
    /// A snapshot payload extent or digest is invalid.
    SnapshotPayload,
    /// A numeric snapshot value leaves its exact finite domain.
    SnapshotFiniteDomain,
    /// A reset-generation ledger leaves its ordered PRNG-001 domain.
    LedgerDomain,
    /// The event does not bind the trusted action identity.
    EventActionIdentity,
    /// The event does not bind the plan, policy, seed, or optimizer.
    EventPlanBinding,
    /// The event does not bind the pre/post generations, ledgers, and lineage.
    EventGenerationBinding,
    /// The event slice inventory disagrees with the advisory plan.
    EventSliceInventory,
    /// An event slice carries a malformed material digest.
    EventSliceDigest,
    /// The post-reset generation ledger is not the exact selected advance.
    LedgerAdvance,
    /// An event slice does not bind its OPT-AGE-001 cohort and reset generation.
    EventCohortBinding,
    /// Independent PRNG-001 reset-material replay failed authentication.
    MaterialReplay,
    /// An unselected parameter element changed.
    UntouchedParameter,
    /// A selected parameter slice differs from replayed material.
    SelectedParameterMaterial,
    /// A binary32 optimizer moment differs from the exact reset image.
    Binary32MomentImage,
    /// Independent blockwise-q8 replay returned invalid evidence.
    Q8MomentReplay,
    /// Blockwise-q8 codes or scales differ from the replayed image.
    Q8MomentImage,
    /// Reset changed cohort inventory or the independent update receipt.
    CohortInventory,
    /// Selected and untouched cohort products have invalid post-reset values.
    CohortValues,
}

impl CompletedResetValidationRule {
    /// Returns the stable protocol error identity for this closed rule.
    #[must_use]
    pub const fn id(self) -> &'static str {
        RULE_IDS[self as usize]
    }
}

const RULE_IDS: [&str; CompletedResetValidationRule::CohortValues as usize + 1] = [
    "diagnostics.completed_reset.input_authentication",
    "diagnostics.completed_reset.snapshot_authority",
    "diagnostics.completed_reset.snapshot_inventory",
    "diagnostics.completed_reset.snapshot_representation",
    "diagnostics.completed_reset.snapshot_payload",
    "diagnostics.completed_reset.snapshot_finite_domain",
    "diagnostics.completed_reset.ledger_domain",
    "diagnostics.completed_reset.event_action_identity",
    "diagnostics.completed_reset.event_plan_binding",
    "diagnostics.completed_reset.event_generation_binding",
    "diagnostics.completed_reset.event_slice_inventory",
    "diagnostics.completed_reset.event_slice_digest",
    "diagnostics.completed_reset.ledger_advance",
    "diagnostics.completed_reset.event_cohort_binding",
    "diagnostics.completed_reset.material_replay",
    "diagnostics.completed_reset.untouched_parameter",
    "diagnostics.completed_reset.selected_parameter_material",
    "diagnostics.completed_reset.binary32_moment_image",
    "diagnostics.completed_reset.q8_moment_replay",
    "diagnostics.completed_reset.q8_moment_image",
    "diagnostics.completed_reset.cohort_inventory",
    "diagnostics.completed_reset.cohort_values",
];
