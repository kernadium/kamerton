//! Native compute stores retained by one generation-bound forward invocation.

use super::{ComputeProfile, LogicalTensor};

pub(super) struct BlockState {
    pub(super) normalized: LogicalTensor,
    pub(super) reciprocal: Vec<f32>,
    pub(super) mean_square: Vec<f32>,
    pub(super) up: LogicalTensor,
    pub(super) gate: LogicalTensor,
    pub(super) gated: LogicalTensor,
    pub(super) down: LogicalTensor,
}

/// Owned, validated, once-rounded training input reusable across steps without cloning.
pub struct PreparedTrainingInput {
    pub(super) tensor: LogicalTensor,
    pub(super) identity: super::content_identity::ContentIdentity,
    pub(super) profile: ComputeProfile,
}

pub(super) struct GraphActivations {
    pub(super) streams: Vec<LogicalTensor>,
    pub(super) blocks: Vec<BlockState>,
    pub(super) final_normalized: LogicalTensor,
    pub(super) final_reciprocal: Vec<f32>,
    pub(super) final_mean_square: Vec<f32>,
    pub(super) output: LogicalTensor,
}

pub(super) struct BorrowedForwardState<'input> {
    pub(super) input_identity: &'input super::content_identity::ContentIdentity,
    pub(super) generation: &'input str,
    pub(super) batch_identity: &'input str,
    pub(super) input: &'input LogicalTensor,
    pub(super) streams: &'input [LogicalTensor],
    pub(super) blocks: &'input [BlockState],
    pub(super) final_normalized: &'input LogicalTensor,
    pub(super) final_reciprocal: &'input [f32],
    pub(super) output: &'input LogicalTensor,
}

/// Immutable authority and actual typed logical stores from one complete forward.
pub struct ForwardState {
    pub(super) projection_contraction_route: super::ProjectionContractionRoute,
    pub(super) input_identity: super::content_identity::ContentIdentity,
    pub(super) generation: String,
    pub(super) batch_identity: String,
    pub(super) input: LogicalTensor,
    pub(super) streams: Vec<LogicalTensor>,
    pub(super) blocks: Vec<BlockState>,
    pub(super) final_normalized: LogicalTensor,
    pub(super) final_reciprocal: Vec<f32>,
    pub(super) final_mean_square: Vec<f32>,
    pub(super) output: LogicalTensor,
}

impl ForwardState {
    pub(super) fn as_borrowed(&self) -> BorrowedForwardState<'_> {
        BorrowedForwardState {
            input_identity: &self.input_identity,
            generation: &self.generation,
            batch_identity: &self.batch_identity,
            input: &self.input,
            streams: &self.streams,
            blocks: &self.blocks,
            final_normalized: &self.final_normalized,
            final_reciprocal: &self.final_reciprocal,
            output: &self.output,
        }
    }
    /// Reports the actual forward projection association.
    #[must_use]
    pub const fn projection_contraction_route(&self) -> super::ProjectionContractionRoute {
        self.projection_contraction_route
    }

    /// Borrows the final graph prediction in its real compute-storage representation.
    #[must_use]
    pub const fn output(&self) -> &LogicalTensor {
        &self.output
    }

    /// Returns the master generation owning every retained activation.
    #[must_use]
    pub fn generation(&self) -> &str {
        &self.generation
    }

    /// Returns the explicit caller-authenticated ordered batch identity.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Reports actual retained compute-store bytes, never a logical-width estimate.
    #[must_use]
    pub fn logical_byte_count(&self) -> usize {
        self.input.byte_count()
            + self
                .streams
                .iter()
                .map(LogicalTensor::byte_count)
                .sum::<usize>()
            + self
                .blocks
                .iter()
                .map(|block| {
                    block.normalized.byte_count()
                        + block.up.byte_count()
                        + block.gate.byte_count()
                        + block.gated.byte_count()
                        + block.down.byte_count()
                })
                .sum::<usize>()
            + self.final_normalized.byte_count()
            + self.output.byte_count()
    }
}
