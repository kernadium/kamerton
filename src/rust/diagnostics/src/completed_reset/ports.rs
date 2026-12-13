//! Consumer-owned read-only ports for snapshot and deterministic replay evidence.

use kamerton_configuration::ParameterShapeDescriptor;

use super::{
    CompletedResetBinary32Payload, CompletedResetEventSliceSnapshot, CompletedResetMomentSnapshot,
    CompletedResetStateSnapshot,
};
use crate::DiagnosticError;

/// Runner-owned source that fully authenticates schema bytes before exposing an immutable view.
pub trait CompletedResetSnapshotSource {
    /// Captures one complete snapshot or explicitly reports that no snapshot was retained.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic refusal when source-level schema admission fails.
    fn capture_authenticated(&self)
    -> Result<Option<CompletedResetStateSnapshot>, DiagnosticError>;
}

/// Borrowed inputs to independent PRNG-001 reset-material replay.
pub struct CompletedResetMaterialReplayRequest<'input> {
    pub(super) configuration_sha256: &'input str,
    pub(super) current_parameter_generation_id: &'input str,
    pub(super) parameter_seed: &'input str,
    pub(super) initialization_identity_sha256: &'input str,
    pub(super) selected_slices: &'input [CompletedResetEventSliceSnapshot],
}

impl CompletedResetMaterialReplayRequest<'_> {
    /// Returns the authenticated configuration identity.
    #[must_use]
    pub const fn configuration_sha256(&self) -> &str {
        self.configuration_sha256
    }

    /// Returns the pre-reset parameter generation.
    #[must_use]
    pub const fn current_parameter_generation_id(&self) -> &str {
        self.current_parameter_generation_id
    }

    /// Returns the canonical hexadecimal parameter seed.
    #[must_use]
    pub const fn parameter_seed(&self) -> &str {
        self.parameter_seed
    }

    /// Returns the authenticated initialization lineage.
    #[must_use]
    pub const fn initialization_identity_sha256(&self) -> &str {
        self.initialization_identity_sha256
    }

    /// Returns selected event slices in exact event order.
    #[must_use]
    pub const fn selected_slices(&self) -> &[CompletedResetEventSliceSnapshot] {
        self.selected_slices
    }
}

/// Independently replayed PRNG-001 material for one event slice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetMaterialSlice {
    selection: CompletedResetEventSliceSnapshot,
    up_projection_row: CompletedResetBinary32Payload,
    gate_projection_row: CompletedResetBinary32Payload,
    down_projection_column: CompletedResetBinary32Payload,
    up_projection_event_sha256: String,
    gate_projection_event_sha256: String,
    down_projection_event_sha256: String,
}

impl CompletedResetMaterialSlice {
    /// Captures one replay result and the three digests independently derived for event binding.
    #[must_use]
    pub fn new(
        selection: CompletedResetEventSliceSnapshot,
        up_projection_row: CompletedResetBinary32Payload,
        gate_projection_row: CompletedResetBinary32Payload,
        down_projection_column: CompletedResetBinary32Payload,
        up_projection_event_sha256: impl Into<String>,
        gate_projection_event_sha256: impl Into<String>,
        down_projection_event_sha256: impl Into<String>,
    ) -> Self {
        Self {
            selection,
            up_projection_row,
            gate_projection_row,
            down_projection_column,
            up_projection_event_sha256: up_projection_event_sha256.into(),
            gate_projection_event_sha256: gate_projection_event_sha256.into(),
            down_projection_event_sha256: down_projection_event_sha256.into(),
        }
    }

    /// Returns the exact event slice replayed by this result.
    #[must_use]
    pub const fn selection(&self) -> &CompletedResetEventSliceSnapshot {
        &self.selection
    }

    /// Returns the replayed up-projection row.
    #[must_use]
    pub const fn up_projection_row(&self) -> &CompletedResetBinary32Payload {
        &self.up_projection_row
    }

    /// Returns the replayed gate-projection row.
    #[must_use]
    pub const fn gate_projection_row(&self) -> &CompletedResetBinary32Payload {
        &self.gate_projection_row
    }

    /// Returns the replayed down-projection column.
    #[must_use]
    pub const fn down_projection_column(&self) -> &CompletedResetBinary32Payload {
        &self.down_projection_column
    }

    /// Returns the independently derived up-row event digest.
    #[must_use]
    pub fn up_projection_event_sha256(&self) -> &str {
        &self.up_projection_event_sha256
    }

    /// Returns the independently derived gate-row event digest.
    #[must_use]
    pub fn gate_projection_event_sha256(&self) -> &str {
        &self.gate_projection_event_sha256
    }

    /// Returns the independently derived down-column event digest.
    #[must_use]
    pub fn down_projection_event_sha256(&self) -> &str {
        &self.down_projection_event_sha256
    }
}

/// Independent PRNG-001 materializer consumed only by diagnostics validation.
pub trait CompletedResetMaterialReplay {
    /// Replays all selected slices or explicitly reports a missing replay result.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic refusal when deterministic materialization cannot complete.
    fn replay(
        &self,
        request: CompletedResetMaterialReplayRequest<'_>,
    ) -> Result<Option<Vec<CompletedResetMaterialSlice>>, DiagnosticError>;
}

/// Closed optimizer-moment identity supplied to blockwise-q8 replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompletedResetMomentKind {
    /// First Adam moment.
    First,
    /// Second raw Adam moment.
    Second,
}

/// Borrowed inputs to independent touched-block q8 re-encoding.
pub struct CompletedResetQ8ReplayRequest<'input> {
    pub(super) parameter: &'input ParameterShapeDescriptor,
    pub(super) moment_kind: CompletedResetMomentKind,
    pub(super) before: &'input CompletedResetMomentSnapshot,
    pub(super) selected_elements: &'input [bool],
}

impl CompletedResetQ8ReplayRequest<'_> {
    /// Returns the exact configuration-owned parameter descriptor.
    #[must_use]
    pub const fn parameter(&self) -> &ParameterShapeDescriptor {
        self.parameter
    }

    /// Returns which Adam moment must be replayed.
    #[must_use]
    pub const fn moment_kind(&self) -> CompletedResetMomentKind {
        self.moment_kind
    }

    /// Returns the authenticated pre-reset raw moment image.
    #[must_use]
    pub const fn before(&self) -> &CompletedResetMomentSnapshot {
        self.before
    }

    /// Returns one selection bit per parameter element.
    #[must_use]
    pub const fn selected_elements(&self) -> &[bool] {
        self.selected_elements
    }
}

/// Independent OPT-STATE-001 blockwise-q8 replay consumed only by diagnostics validation.
pub trait CompletedResetQ8Replay {
    /// Replays one complete raw q8 moment image or explicitly reports a missing result.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic refusal when exact touched-block re-encoding cannot complete.
    fn replay(
        &self,
        request: CompletedResetQ8ReplayRequest<'_>,
    ) -> Result<Option<CompletedResetMomentSnapshot>, DiagnosticError>;
}
