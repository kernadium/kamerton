//! `last_reset_event` for state consumers (PROTOCOL-001 `state_lineage_inputs`).
//!
//! The previously produced event is supplied exactly when the authenticated ledger has entries.
//! It is decoded under rust_cubecl's current consumed-meaning maps (foreign meanings are refused,
//! never relabelled) and bound to the current ledger, record, seed, optimizer variant
//! and plan. Loading it is not execution or replay of that reset.
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};

use crate::CubeClTrainingState;
use crate::optimizer::{
    OptimizerResetEvent, ResetLineage, bind_last_reset_event, decode_reset_event,
};

use super::artifact_authentication::AuthenticatedInputs;
use super::operation_failure::OperationFailure;

/// The optional state-lineage role.
pub(super) const ROLE: &str = "last_reset_event";

/// Decodes one supplied event: a malformed or superseded event is persisted-format exit 4.
pub(super) fn decode(bytes: &[u8]) -> Result<OptimizerResetEvent, OperationFailure> {
    decode_reset_event(bytes)
        .map_err(|error| OperationFailure::io(format!("last reset event: {error}")))
}

/// Returns the authenticated bytes of a supplied `last_reset_event`, else `None`.
pub(super) fn supplied<'a>(
    request: &EngineRequest,
    authenticated: &'a AuthenticatedInputs,
) -> Result<Option<&'a [u8]>, OperationFailure> {
    if !request.inputs().iter().any(|input| input.name() == ROLE) {
        return Ok(None);
    }
    authenticated
        .bytes(ROLE)
        .map(Some)
        .ok_or_else(|| OperationFailure::io("last reset event was not authenticated"))
}

/// Requires the `supplied` event exactly when `training`'s ledger has entries and binds it to the
/// state whose ledger input is `ledger`.
pub(super) fn require_bound(
    supplied: Option<&[u8]>,
    training: &CubeClTrainingState,
    ledger: &ArtifactReference,
) -> Result<(), OperationFailure> {
    let bytes = match (
        training.neuron_reset_ledger().entries().is_empty(),
        supplied,
    ) {
        (true, None) => return Ok(()),
        (true, Some(_)) => {
            return Err(OperationFailure::usage(
                "last_reset_event is supplied only while the ledger has entries",
            ));
        }
        (false, None) => {
            return Err(OperationFailure::usage(
                "a ledger with entries requires its last_reset_event",
            ));
        }
        (false, Some(bytes)) => bytes,
    };
    let event = decode(bytes)?;
    let seed = format!(
        "0x{:016x}",
        training.initialization_record().parameter_seed()
    );
    bind_last_reset_event(
        &ResetLineage {
            configuration: training.configuration(),
            ledger: training.neuron_reset_ledger(),
            ledger_sha256: ledger.sha256(),
            parameter_seed_identity: &seed,
        },
        &event,
    )
    .map_err(OperationFailure::usage)
}
