//! Ordinary host-state receipt projection; numerical/state ownership and artifact lookup stay callers'.

use crate::operation_error::OperationFailure;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue,
    snapshot_json::{content, object, string},
};

/// Existing caller-specific artifact refusal semantics, preserved during the host mechanism move.
pub type ArtifactLookup =
    for<'a> fn(&'a [ArtifactReference], &str) -> Result<&'a ArtifactReference, OperationFailure>;

/// Actual phase identity captured by the engine's live state owner.
pub struct StateSide<'a> {
    /// Actual transaction generation.
    pub generation: &'a str,
    /// Actual cohort update count.
    pub update_count: u64,
}

/// Projects the existing four-member before/after state join and original freeze identity.
///
/// # Errors
/// Preserves the caller's missing-artifact refusal without inferring state from expected results.
pub fn update(
    request: &EngineRequest,
    before: StateSide<'_>,
    after: StateSide<'_>,
    outputs: &[ArtifactReference],
    find: ArtifactLookup,
) -> Result<ProtocolJsonValue, OperationFailure> {
    Ok(object(vec![
        ("before", state_side(request.inputs(), before, false, find)?),
        ("after", state_side(outputs, after, true, find)?),
        (
            "freeze_selection_artifact_identity",
            content(crate::training_state::reference(
                request,
                "freeze_selection",
            )?),
        ),
    ]))
}

fn state_side(
    artifacts: &[ArtifactReference],
    identity: StateSide<'_>,
    next: bool,
    find: ArtifactLookup,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let mut fields = Vec::new();
    for role in [
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
    ] {
        let name = if next {
            format!("next_{role}")
        } else {
            role.to_owned()
        };
        fields.push((role, content(find(artifacts, &name)?)));
    }
    fields.push(("parameter_generation_id", string(identity.generation)));
    fields.push(("update_count", string(identity.update_count)));
    Ok(object(fields))
}
