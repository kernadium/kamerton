//! Complete host validation of authenticated optimizer-state TensorPack records.

use kamerton_dtypes::{
    BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8CodecError, BlockwiseQ8MomentKind,
    validate_blockwise_q8_block,
};
use kamerton_host_optimizer::authenticated_q8_codebook;
use kamerton_tensorpack::{
    Binary32PayloadDecodeError, TensorRecord, decode_binary32_payload, decode_tensorpack,
    verify_record_inventory,
};

use super::OptimizerStateLoadError;
use super::load_artifact::PayloadIdentity;
use super::load_layout::{StateRecordLayout, StateRecordRole, entry_for_role, resource_budget};

pub(super) fn decode_state_records(
    bytes: &[u8],
    identity: &PayloadIdentity,
    layout: &[StateRecordLayout],
) -> Result<Vec<TensorRecord>, OptimizerStateLoadError> {
    let budget = resource_budget(layout)?;
    if identity.byte_count() != budget.maximum_file_byte_count() {
        return Err(OptimizerStateLoadError::StateExtentMismatch {
            expected: budget.maximum_file_byte_count(),
            actual: identity.byte_count(),
        });
    }
    let records = decode_tensorpack(bytes, identity.sha256(), budget)?;
    authenticate_inventory(layout, &records)?;
    validate_records(layout, &records)?;
    Ok(records)
}

fn authenticate_inventory(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
) -> Result<(), OptimizerStateLoadError> {
    if verify_record_inventory(
        layout.iter().map(|entry| {
            let descriptor = entry.descriptor();
            (
                descriptor.canonical_name(),
                descriptor.data_type(),
                descriptor.shape().dimensions(),
            )
        }),
        records,
    ) {
        Ok(())
    } else {
        Err(OptimizerStateLoadError::StateInventoryMismatch)
    }
}

fn validate_records(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
) -> Result<(), OptimizerStateLoadError> {
    authenticate_codebooks_if_present(layout)?;
    for (entry, record) in layout.iter().zip(records) {
        match entry.role() {
            StateRecordRole::Binary32First(_) => validate_binary32(record.payload(), false)?,
            StateRecordRole::Binary32Second(_) => validate_binary32(record.payload(), true)?,
            StateRecordRole::FirstBetaProduct | StateRecordRole::SecondBetaProduct => {
                validate_age_products(record.payload())?;
            }
            StateRecordRole::Q8FirstCode(index) => {
                validate_q8(layout, records, index, BlockwiseQ8MomentKind::First)?;
            }
            StateRecordRole::Q8SecondCode(index) => {
                validate_q8(layout, records, index, BlockwiseQ8MomentKind::Second)?;
            }
            StateRecordRole::Q8FirstScale(_)
            | StateRecordRole::Q8SecondScale(_)
            | StateRecordRole::UpdateCount => {}
        }
    }
    Ok(())
}

fn authenticate_codebooks_if_present(
    layout: &[StateRecordLayout],
) -> Result<(), OptimizerStateLoadError> {
    if !layout.iter().any(|entry| {
        matches!(
            entry.role(),
            StateRecordRole::Q8FirstCode(_) | StateRecordRole::Q8SecondCode(_)
        )
    }) {
        return Ok(());
    }
    for kind in [BlockwiseQ8MomentKind::First, BlockwiseQ8MomentKind::Second] {
        let _ = authenticated_q8_codebook(kind)
            .map_err(|_| OptimizerStateLoadError::InvalidStateValue)?;
    }
    Ok(())
}

fn validate_q8(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    parameter_index: u64,
    kind: BlockwiseQ8MomentKind,
) -> Result<(), OptimizerStateLoadError> {
    let (code_role, scale_role) = match kind {
        BlockwiseQ8MomentKind::First => (
            StateRecordRole::Q8FirstCode(parameter_index),
            StateRecordRole::Q8FirstScale(parameter_index),
        ),
        BlockwiseQ8MomentKind::Second => (
            StateRecordRole::Q8SecondCode(parameter_index),
            StateRecordRole::Q8SecondScale(parameter_index),
        ),
    };
    let codes = record_for_role(layout, records, code_role)?.payload();
    let scales = decode_binary32(record_for_role(layout, records, scale_role)?.payload())?;
    for (block_number, scale) in scales.into_iter().enumerate() {
        let start = block_number
            .checked_mul(BLOCKWISE_Q8_BLOCK_SIZE)
            .ok_or(OptimizerStateLoadError::ResourceBudgetOverflow)?;
        let stop = start
            .checked_add(BLOCKWISE_Q8_BLOCK_SIZE)
            .map(|value| value.min(codes.len()))
            .ok_or(OptimizerStateLoadError::ResourceBudgetOverflow)?;
        let block = codes
            .get(start..stop)
            .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
        validate_blockwise_q8_block(kind, block, scale).map_err(map_q8_error)?;
    }
    Ok(())
}

fn record_for_role<'record>(
    layout: &[StateRecordLayout],
    records: &'record [TensorRecord],
    role: StateRecordRole,
) -> Result<&'record TensorRecord, OptimizerStateLoadError> {
    let name = entry_for_role(layout, role)?.descriptor().canonical_name();
    records
        .iter()
        .find(|record| record.name().as_str() == name)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)
}

fn validate_binary32(payload: &[u8], nonnegative: bool) -> Result<(), OptimizerStateLoadError> {
    for value in decode_binary32(payload)? {
        if !value.is_finite() {
            return Err(OptimizerStateLoadError::NonFiniteStateValue);
        }
        if nonnegative && value < 0.0 {
            return Err(OptimizerStateLoadError::InvalidStateValue);
        }
    }
    Ok(())
}

fn validate_age_products(payload: &[u8]) -> Result<(), OptimizerStateLoadError> {
    for value in decode_binary32(payload)? {
        if !value.is_finite() {
            return Err(OptimizerStateLoadError::NonFiniteStateValue);
        }
        if !(0.0..=1.0).contains(&value) || value.to_bits() == 0x8000_0000 {
            return Err(OptimizerStateLoadError::InvalidStateValue);
        }
    }
    Ok(())
}

fn decode_binary32(payload: &[u8]) -> Result<Vec<f32>, OptimizerStateLoadError> {
    decode_binary32_payload(payload).map_err(|error| match error {
        Binary32PayloadDecodeError::UnalignedByteCount => {
            OptimizerStateLoadError::StateInventoryMismatch
        }
        Binary32PayloadDecodeError::AllocationFailed => OptimizerStateLoadError::AllocationFailed,
    })
}

const fn map_q8_error(error: BlockwiseQ8CodecError) -> OptimizerStateLoadError {
    match error {
        BlockwiseQ8CodecError::InvalidBlockExtent => {
            OptimizerStateLoadError::StateInventoryMismatch
        }
        BlockwiseQ8CodecError::NonFiniteValue => OptimizerStateLoadError::NonFiniteStateValue,
        BlockwiseQ8CodecError::InvalidValue => OptimizerStateLoadError::InvalidStateValue,
    }
}
