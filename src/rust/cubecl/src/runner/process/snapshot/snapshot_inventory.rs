//! Shared parameter and TensorPack snapshot projections with engine failure classifications.
use super::operation_failure::OperationFailure;
use super::snapshot_json::digest;
use kamerton_configuration::{ModelConfiguration, parameter_snapshot_inventory};
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_tensorpack::{SnapshotInventoryError, snapshot_record_inventory};

pub(super) fn parameters(model: &ModelConfiguration) -> Result<String, OperationFailure> {
    let rows = parameter_snapshot_inventory(model).map_err(OperationFailure::usage)?;
    digest(&rows)
}

pub(super) fn gradients(bytes: &[u8]) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_record_inventory(bytes, &[ElementDataType::Binary32]).map_err(|error| match error {
        SnapshotInventoryError::DataType => {
            OperationFailure::failed("gradient snapshot must contain FP32 gradients")
        }
        other => OperationFailure::failed(other),
    })
}

pub(super) fn records(bytes: &[u8]) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_record_inventory(
        bytes,
        &[
            ElementDataType::Binary32,
            ElementDataType::BFloat16,
            ElementDataType::Unsigned8,
        ],
    )
    .map_err(|error| match error {
        SnapshotInventoryError::DataType => {
            OperationFailure::failed("snapshot payload dtype is not published by rust_cubecl")
        }
        other => OperationFailure::failed(other),
    })
}

pub(super) fn require_payload_records(
    payload: &ProtocolJsonValue,
    bytes: &[u8],
    mismatch_message: &'static str,
) -> Result<(), OperationFailure> {
    let expected_records =
        records(bytes).map_err(|failure| OperationFailure::io(failure.message))?;
    let expected_digest = digest(&expected_records)?;
    if payload.object_members().map(<[_]>::len) != Some(3)
        || payload.object_member("records").map(digest).transpose()?
            != Some(expected_digest.clone())
        || payload.object_member("records_sha256")
            != Some(&ProtocolJsonValue::String(expected_digest.into()))
    {
        return Err(OperationFailure::io(mismatch_message));
    }
    Ok(())
}
