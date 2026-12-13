//! Complete pre- or post-reset state evidence.

use super::{
    CompletedResetCohortSnapshot, CompletedResetEventSnapshot, CompletedResetLedgerSnapshot,
    CompletedResetParameterSnapshot,
};

/// Top-level scalar fields of one completed-reset state snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetStateFields {
    /// Snapshot schema identity.
    pub schema_id: String,
    /// Authenticated configuration identity.
    pub configuration_sha256: String,
    /// Parameter-generation identity.
    pub parameter_generation_id: String,
    /// Closed optimizer-variant identity.
    pub optimizer_variant_id: String,
}

/// Complete diagnostics-owned immutable pre- or post-reset snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetStateSnapshot {
    fields: CompletedResetStateFields,
    parameters: Box<[CompletedResetParameterSnapshot]>,
    cohorts: CompletedResetCohortSnapshot,
    ledger: CompletedResetLedgerSnapshot,
    last_reset_event: Option<CompletedResetEventSnapshot>,
}

impl CompletedResetStateSnapshot {
    /// Current diagnostics-owned snapshot schema identity.
    pub const SCHEMA_ID: &'static str = "kamerton.educational-completed-reset-snapshot/v1";

    /// Captures one complete immutable snapshot supplied by a runner-owned authenticated adapter.
    #[must_use]
    pub fn new(
        fields: CompletedResetStateFields,
        parameters: &[CompletedResetParameterSnapshot],
        cohorts: CompletedResetCohortSnapshot,
        ledger: CompletedResetLedgerSnapshot,
        last_reset_event: Option<CompletedResetEventSnapshot>,
    ) -> Self {
        Self {
            fields,
            parameters: parameters.into(),
            cohorts,
            ledger,
            last_reset_event,
        }
    }

    /// Returns the top-level scalar fields.
    #[must_use]
    pub const fn fields(&self) -> &CompletedResetStateFields {
        &self.fields
    }

    /// Returns parameters and raw moments in canonical GRAPH-001 order.
    #[must_use]
    pub fn parameters(&self) -> &[CompletedResetParameterSnapshot] {
        &self.parameters
    }

    /// Returns the dense OPT-AGE-001 cohort-age evidence.
    #[must_use]
    pub const fn cohorts(&self) -> &CompletedResetCohortSnapshot {
        &self.cohorts
    }

    /// Returns the authenticated reset-generation ledger view.
    #[must_use]
    pub const fn ledger(&self) -> &CompletedResetLedgerSnapshot {
        &self.ledger
    }

    /// Returns the latest completed-reset event when retained.
    #[must_use]
    pub const fn last_reset_event(&self) -> Option<&CompletedResetEventSnapshot> {
        self.last_reset_event.as_ref()
    }
}
