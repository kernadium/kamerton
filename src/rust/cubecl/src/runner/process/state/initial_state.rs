//! PROTOCOL-001 `parameter_generation_authority.initialization`: the one state a consumer may use
//! without a producer report.
//!
//! A graph-only capture's generation is its fingerprint, which is authority only for the
//! authenticated initial training state: the parameters are the record's initial parameters; the
//! descriptor generation, joined by `load_state`, is the record's initial generation and the
//! recomputed fingerprint; the optimizer payload is the record's initial state; the update count is
//! zero; and the authenticated reset ledger is empty.
use kamerton_contracts::v1::ArtifactReference;

use crate::CubeClTrainingState;

use super::operation_failure::OperationFailure;
use super::update_evidence;

/// The consumed artifacts the rule compares with the training state's initialization record.
pub(super) struct ConsumedState<'a> {
    pub(super) parameters: &'a ArtifactReference,
    pub(super) state_tensorpack: &'a ArtifactReference,
    pub(super) state_bytes: &'a [u8],
}

/// Refuses as a usage error unless `training` holds its record's initial training state.
pub(super) fn require_initial_state(
    training: &CubeClTrainingState,
    consumed: &ConsumedState<'_>,
) -> Result<(), OperationFailure> {
    let engine = training.engine();
    let record = training.initialization_record();
    let same = |declared: Option<&ArtifactReference>, actual: &ArtifactReference| {
        declared.is_some_and(|declared| {
            declared.byte_count() == actual.byte_count() && declared.sha256() == actual.sha256()
        })
    };
    if Some(engine.parameter_generation_id()) != engine.parameter_fingerprint()
        || record.parameter_generation_id() != engine.parameter_generation_id().as_str()
        || !same(Some(record.parameter_tensorpack()), consumed.parameters)
        || !same(record.initial_state_tensorpack(), consumed.state_tensorpack)
        || update_evidence::update_count(consumed.state_bytes)? != 0
        || !training.neuron_reset_ledger().entries().is_empty()
    {
        return Err(OperationFailure::usage(
            "a graph-only generation is authority only for the initial training state",
        ));
    }
    Ok(())
}
