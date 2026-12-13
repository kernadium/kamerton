//! State-only explicit checkpoint materialization over the comparison readback substrate.

use burn::tensor::{TensorData, Transaction};
use kamerton_tensorpack::{TensorRecord, encode_tensorpack};

use super::{
    BurnOptimizerComparisonExportError, ExportMember, ExportTensorDescriptor,
    append_optimizer_state, canonical_payload, empty_records, optimizer_state_tensor_count,
};
use crate::backend_adapter::BurnOptimizerAllocation;
use crate::optimizer::OptimizerState;

pub(crate) struct MaterializedOptimizerStateTensorPack {
    pub(crate) bytes: Vec<u8>,
    pub(crate) tensor_count: u32,
    pub(crate) payload_byte_count: u64,
}

pub(crate) fn materialize_optimizer_state_tensorpack(
    state: &OptimizerState<BurnOptimizerAllocation>,
) -> Result<MaterializedOptimizerStateTensorPack, BurnOptimizerComparisonExportError> {
    #[cfg(test)]
    crate::transfer_observation::optimizer();
    let expected = optimizer_state_tensor_count(state)?;
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(expected)
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    let mut transaction = Transaction::default();
    append_optimizer_state(
        state,
        ExportMember::SourceOptimizerState,
        &mut transaction,
        &mut descriptors,
    )?;
    let data =
        transaction
            .try_execute()
            .map_err(|error| BurnOptimizerComparisonExportError::Runtime {
                detail: format!("{error:?}"),
            })?;
    if data.len() != expected || descriptors.len() != expected {
        return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
    }
    let records = state_records(descriptors, data)?;
    let tensor_count = u32::try_from(records.len())
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    let payload_byte_count = records.iter().try_fold(0_u64, |total, record| {
        total
            .checked_add(
                u64::try_from(record.payload().len())
                    .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?,
            )
            .ok_or(BurnOptimizerComparisonExportError::AllocationFailed)
    })?;
    Ok(MaterializedOptimizerStateTensorPack {
        bytes: encode_tensorpack(records)?,
        tensor_count,
        payload_byte_count,
    })
}

fn state_records(
    descriptors: Vec<ExportTensorDescriptor>,
    data: Vec<TensorData>,
) -> Result<Vec<TensorRecord>, BurnOptimizerComparisonExportError> {
    let mut records = empty_records(descriptors.len())?;
    for (descriptor, value) in descriptors.into_iter().zip(data) {
        if descriptor.member != ExportMember::SourceOptimizerState {
            return Err(BurnOptimizerComparisonExportError::InventoryMismatch);
        }
        let payload = canonical_payload(&descriptor, &value)?;
        records.push(TensorRecord::new(
            descriptor.name,
            descriptor.data_type,
            descriptor.dimensions,
            payload,
        )?);
    }
    Ok(records)
}
