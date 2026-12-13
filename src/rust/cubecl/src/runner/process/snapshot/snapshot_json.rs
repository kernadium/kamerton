//! Shared protocol snapshot projections with the engine's failure classification.
use super::operation_failure::OperationFailure;
use kamerton_contracts::v1::{ProtocolJsonValue, snapshot_json};
pub(super) use snapshot_json::{array, content, object, string};
pub(super) fn digest(value: &ProtocolJsonValue) -> Result<String, OperationFailure> {
    snapshot_json::digest(value).map_err(OperationFailure::failed)
}
pub(super) fn field(
    value: &ProtocolJsonValue,
    name: &str,
) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_json::field(value, name)
        .ok_or_else(|| OperationFailure::failed("snapshot projection member absent"))
}
