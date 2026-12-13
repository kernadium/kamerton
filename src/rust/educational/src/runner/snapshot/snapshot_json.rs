//! Educational refusal mapping for the single contracts snapshot projection implementation.

use super::super::operation_error::OperationFailure;
use kamerton_contracts::v1::{ProtocolJsonValue, snapshot_json};

pub(in crate::runner) use kamerton_contracts::v1::snapshot_json::{
    array, content, digest, object, string,
};

pub(in crate::runner) fn field(
    value: &ProtocolJsonValue,
    name: &str,
) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_json::field(value, name)
        .ok_or_else(|| OperationFailure::failed("snapshot projection member absent"))
}
