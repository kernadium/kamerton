//! Protocol inventory projections derived from admitted plans and authenticated TensorPack bytes.

use super::super::operation_error::OperationFailure;
use super::snapshot_json::digest;
use crate::configuration::ModelConfiguration;
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_tensorpack::{SnapshotInventoryError, snapshot_record_inventory};

const ALL_TENSORPACK_DATA_TYPES: &[ElementDataType] = &[
    ElementDataType::Binary32,
    ElementDataType::Binary64,
    ElementDataType::Binary16,
    ElementDataType::BFloat16,
    ElementDataType::Unsigned8,
    ElementDataType::Signed8,
    ElementDataType::Unsigned32,
    ElementDataType::Unsigned64,
];

pub(in crate::runner) fn parameters(
    model: &ModelConfiguration,
) -> Result<String, OperationFailure> {
    let inventory = kamerton_configuration::parameter_snapshot_inventory(model)
        .map_err(OperationFailure::usage)?;
    Ok(digest(&inventory)?)
}

pub(in crate::runner) fn gradients(bytes: &[u8]) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_record_inventory(bytes, &[ElementDataType::Binary32]).map_err(|error| match error {
        SnapshotInventoryError::DataType => {
            OperationFailure::failed("gradient snapshot must contain FP32 gradients")
        }
        other => OperationFailure::failed(other),
    })
}

pub(in crate::runner) fn cache(bytes: &[u8]) -> Result<ProtocolJsonValue, OperationFailure> {
    snapshot_record_inventory(bytes, ALL_TENSORPACK_DATA_TYPES).map_err(OperationFailure::io)
}
