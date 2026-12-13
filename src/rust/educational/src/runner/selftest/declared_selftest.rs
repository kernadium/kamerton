//! Build-owned rust_educational roster expansion from retained shared material; no fixture execution.

use kamerton_contracts::v1::{ProtocolJsonValue, expand_selftest_roster};
use kamerton_cryptography::sha256_hex;

use super::super::operation_error::OperationFailure;

pub(in crate::runner) fn build_owned_digest() -> Result<Option<String>, OperationFailure> {
    build_owned_digest_from(retained_inventory())
}

/// The production inventory identity guard, also exercised with substituted bytes by unit tests.
pub(in crate::runner) fn build_owned_digest_from(
    bytes: &[u8],
) -> Result<Option<String>, OperationFailure> {
    let document = admit_build_inventory(bytes)?;
    let roster = expand(&document)?;
    Ok(Some(sha256_hex(&roster)))
}

pub(in crate::runner) fn retained_inventory() -> &'static [u8] {
    kamerton_host_runner::selftest::fixtures::INVENTORY
}

pub(in crate::runner) fn admit_build_inventory(
    bytes: &[u8],
) -> Result<ProtocolJsonValue, OperationFailure> {
    kamerton_runner_support::read_selftest_inventory(bytes, "rust_educational")
        .map_err(OperationFailure::io)
}

pub(in crate::runner) fn expand(document: &ProtocolJsonValue) -> Result<Vec<u8>, OperationFailure> {
    let executions = super::super::protocol::execution_resolution::admitted_executions();
    for execution in &executions {
        super::super::protocol::execution_resolution::resolve_execution(execution)
            .map_err(OperationFailure::io)?;
    }
    // rust_educational retains its finite two-route/eight-row declaration; expansion itself is shared.
    if executions.len() != 2 {
        return Err(OperationFailure::io(
            "rust_educational declaration requires eight unique fixture rows",
        ));
    }
    expand_selftest_roster(document, &executions).map_err(OperationFailure::io)
}
