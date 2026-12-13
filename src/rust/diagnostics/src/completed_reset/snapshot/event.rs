//! Reset-generation ledger and completed-event evidence.

use super::super::CompletedResetBytePayload;

/// One sparse PRNG-001 reset-generation ledger entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompletedResetLedgerEntrySnapshot {
    block_number: u64,
    intermediate_index: u64,
    reset_generation: u32,
}

impl CompletedResetLedgerEntrySnapshot {
    /// Captures one raw ledger entry for later ordered-domain authentication.
    #[must_use]
    pub const fn new(block_number: u64, intermediate_index: u64, reset_generation: u32) -> Self {
        Self {
            block_number,
            intermediate_index,
            reset_generation,
        }
    }

    /// Returns the zero-based residual-block number.
    #[must_use]
    pub const fn block_number(&self) -> u64 {
        self.block_number
    }

    /// Returns the zero-based gated-intermediate member index.
    #[must_use]
    pub const fn intermediate_index(&self) -> u64 {
        self.intermediate_index
    }

    /// Returns the checked per-slice reset generation.
    #[must_use]
    pub const fn reset_generation(&self) -> u32 {
        self.reset_generation
    }
}

/// Typed ledger fields plus authenticated canonical payload bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetLedgerSnapshot {
    initialization_identity_sha256: String,
    entries: Box<[CompletedResetLedgerEntrySnapshot]>,
    canonical_payload: CompletedResetBytePayload,
}

impl CompletedResetLedgerSnapshot {
    /// Captures one raw ledger view; validation authenticates ordering, domain, and payload digest.
    #[must_use]
    pub fn new(
        initialization_identity_sha256: impl Into<String>,
        entries: &[CompletedResetLedgerEntrySnapshot],
        canonical_payload: CompletedResetBytePayload,
    ) -> Self {
        Self {
            initialization_identity_sha256: initialization_identity_sha256.into(),
            entries: entries.into(),
            canonical_payload,
        }
    }

    /// Returns the authenticated initialization-lineage identity candidate.
    #[must_use]
    pub fn initialization_identity_sha256(&self) -> &str {
        &self.initialization_identity_sha256
    }

    /// Returns entries in their declared canonical order.
    #[must_use]
    pub fn entries(&self) -> &[CompletedResetLedgerEntrySnapshot] {
        &self.entries
    }

    /// Returns exact canonical ledger bytes and their declared identity.
    #[must_use]
    pub const fn canonical_payload(&self) -> &CompletedResetBytePayload {
        &self.canonical_payload
    }
}

/// One replayable completed-event slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetEventSliceSnapshot {
    block_number: u64,
    intermediate_index: u64,
    update_cohort_ordinal: u64,
    reset_generation: u32,
    up_projection_row_sha256: String,
    gate_projection_row_sha256: String,
    down_projection_column_sha256: String,
}

impl CompletedResetEventSliceSnapshot {
    /// Captures one raw selected-slice record for later exact authentication.
    #[must_use]
    pub fn new(
        block_number: u64,
        intermediate_index: u64,
        update_cohort_ordinal: u64,
        reset_generation: u32,
        up_projection_row_sha256: impl Into<String>,
        gate_projection_row_sha256: impl Into<String>,
        down_projection_column_sha256: impl Into<String>,
    ) -> Self {
        Self {
            block_number,
            intermediate_index,
            update_cohort_ordinal,
            reset_generation,
            up_projection_row_sha256: up_projection_row_sha256.into(),
            gate_projection_row_sha256: gate_projection_row_sha256.into(),
            down_projection_column_sha256: down_projection_column_sha256.into(),
        }
    }

    /// Returns the zero-based block number.
    #[must_use]
    pub const fn block_number(&self) -> u64 {
        self.block_number
    }

    /// Returns the zero-based intermediate member index.
    #[must_use]
    pub const fn intermediate_index(&self) -> u64 {
        self.intermediate_index
    }

    /// Returns the bound OPT-AGE-001 update-cohort ordinal.
    #[must_use]
    pub const fn update_cohort_ordinal(&self) -> u64 {
        self.update_cohort_ordinal
    }

    /// Returns the bound PRNG-001 reset generation.
    #[must_use]
    pub const fn reset_generation(&self) -> u32 {
        self.reset_generation
    }

    /// Returns the up-projection reset-row digest.
    #[must_use]
    pub fn up_projection_row_sha256(&self) -> &str {
        &self.up_projection_row_sha256
    }

    /// Returns the gate-projection reset-row digest.
    #[must_use]
    pub fn gate_projection_row_sha256(&self) -> &str {
        &self.gate_projection_row_sha256
    }

    /// Returns the down-projection reset-column digest.
    #[must_use]
    pub fn down_projection_column_sha256(&self) -> &str {
        &self.down_projection_column_sha256
    }
}

/// Scalar fields of one completed-reset event snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetEventFields {
    /// Trusted-action identity claimed by the event.
    pub action_identity_sha256: String,
    /// Initialization lineage claimed by the event.
    pub initialization_identity_sha256: String,
    /// Optional external policy identity claimed by the event.
    pub policy_identity_sha256: Option<String>,
    /// Canonical hexadecimal parameter seed.
    pub parameter_seed: String,
    /// Closed optimizer variant identifier.
    pub optimizer_variant_id: String,
    /// Parameter generation before the transaction.
    pub pre_parameter_generation_id: String,
    /// Parameter generation after the transaction.
    pub post_parameter_generation_id: String,
    /// Reset-ledger identity before the transaction.
    pub pre_ledger_sha256: String,
    /// Reset-ledger identity after the transaction.
    pub post_ledger_sha256: String,
}

/// Typed completed-event fields plus authenticated canonical bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetEventSnapshot {
    fields: CompletedResetEventFields,
    selected_slices: Box<[CompletedResetEventSliceSnapshot]>,
    canonical_payload: CompletedResetBytePayload,
}

impl CompletedResetEventSnapshot {
    /// Captures one raw event view; validation proves all typed bindings and payload identity.
    #[must_use]
    pub fn new(
        fields: CompletedResetEventFields,
        selected_slices: &[CompletedResetEventSliceSnapshot],
        canonical_payload: CompletedResetBytePayload,
    ) -> Self {
        Self {
            fields,
            selected_slices: selected_slices.into(),
            canonical_payload,
        }
    }

    /// Returns the scalar event fields.
    #[must_use]
    pub const fn fields(&self) -> &CompletedResetEventFields {
        &self.fields
    }

    /// Returns event slices in their declared order.
    #[must_use]
    pub fn selected_slices(&self) -> &[CompletedResetEventSliceSnapshot] {
        &self.selected_slices
    }

    /// Returns exact canonical event bytes and their declared identity.
    #[must_use]
    pub const fn canonical_payload(&self) -> &CompletedResetBytePayload {
        &self.canonical_payload
    }
}
