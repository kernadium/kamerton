//! Bidirectional complete semantic mapping between optimizer state and TensorPack records.

use kamerton_tensorpack::{TensorName, TensorRecord};

use crate::configuration::{OptimizerVariant, ParameterShapeDescriptor, ParameterShapePlan};

use super::resident::uses_blockwise_q8;
use super::state_layout::{StateRecordLayout, StateRecordRole, physical_layout, semantic_layout};
use super::state_validation::{
    authenticate_codebooks_when_required, validate_ages, validate_binary32_moment,
    validate_q8_blocks,
};
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerParameterMomentState, OptimizerState,
    OptimizerStateCodecError, UpdateCohortAgeState,
};

pub(super) fn records_from_authenticated_state(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    state: &OptimizerState,
) -> Result<Vec<TensorRecord>, OptimizerStateCodecError> {
    let layout = semantic_layout(plan, variant)?;
    let mut records = empty_vec(layout.len())?;
    for entry in layout {
        let (name, data_type, dimensions, role) = entry.into_parts();
        let payload = payload_for_role(state, role)?;
        records.push(TensorRecord::new(
            TensorName::parse(&name)?,
            data_type,
            dimensions,
            payload,
        )?);
    }
    Ok(records)
}

pub(super) fn state_from_records(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    generation_id: String,
    records: &[TensorRecord],
) -> Result<OptimizerState, OptimizerStateCodecError> {
    let layout = physical_layout(plan, variant)?;
    authenticate_inventory(&layout, records)?;
    authenticate_codebooks_when_required(&layout)?;
    let mut entries = empty_parameter_states(plan.parameter_count())?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let first = decode_moment(
            &layout,
            records,
            &descriptor,
            parameter_index,
            variant,
            OptimizerMomentKind::First,
        )?;
        let second = decode_moment(
            &layout,
            records,
            &descriptor,
            parameter_index,
            variant,
            OptimizerMomentKind::Second,
        )?;
        entries.push(OptimizerParameterMomentState::new(
            descriptor, first, second,
        ));
    }
    let ages = decode_ages(plan, &layout, records)?;
    Ok(OptimizerState::fresh(variant, entries, ages, generation_id))
}

fn payload_for_role(
    state: &OptimizerState,
    role: StateRecordRole,
) -> Result<Vec<u8>, OptimizerStateCodecError> {
    match role {
        StateRecordRole::Binary32First(index) => {
            binary32_payload(moment(state, index)?.first_moment(), false)
        }
        StateRecordRole::Binary32Second(index) => {
            binary32_payload(moment(state, index)?.second_moment(), false)
        }
        StateRecordRole::Q8FirstCode(index) => {
            q8_code_payload(moment(state, index)?.first_moment())
        }
        StateRecordRole::Q8FirstScale(index) => {
            binary32_payload(moment(state, index)?.first_moment(), true)
        }
        StateRecordRole::Q8SecondCode(index) => {
            q8_code_payload(moment(state, index)?.second_moment())
        }
        StateRecordRole::Q8SecondScale(index) => {
            binary32_payload(moment(state, index)?.second_moment(), true)
        }
        StateRecordRole::FirstBetaProduct => {
            encode_binary32(state.cohort_ages().first_beta_product())
        }
        StateRecordRole::SecondBetaProduct => {
            encode_binary32(state.cohort_ages().second_beta_product())
        }
        StateRecordRole::UpdateCount => {
            copy_bytes(&state.cohort_ages().update_count().to_le_bytes())
        }
    }
}

fn moment(
    state: &OptimizerState,
    index: u64,
) -> Result<&OptimizerParameterMomentState, OptimizerStateCodecError> {
    let index =
        usize::try_from(index).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    state
        .parameter_states()
        .get(index)
        .ok_or(OptimizerStateCodecError::StateInventoryMismatch)
}

fn binary32_payload(
    storage: &OptimizerMomentStorage,
    scale: bool,
) -> Result<Vec<u8>, OptimizerStateCodecError> {
    let values = if scale {
        storage.blockwise_q8_scales()
    } else {
        storage.binary32_values()
    }
    .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    encode_binary32(values)
}

fn q8_code_payload(storage: &OptimizerMomentStorage) -> Result<Vec<u8>, OptimizerStateCodecError> {
    copy_bytes(
        storage
            .blockwise_q8_codes()
            .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?,
    )
}

fn encode_binary32(values: &[f32]) -> Result<Vec<u8>, OptimizerStateCodecError> {
    kamerton_tensorpack::encode_binary32_payload(values).map_err(|error| match error {
        kamerton_tensorpack::Binary32PayloadEncodeError::ByteCountOverflow => {
            OptimizerStateCodecError::ResourceBudgetOverflow
        }
        kamerton_tensorpack::Binary32PayloadEncodeError::AllocationFailed => {
            OptimizerStateCodecError::AllocationFailed
        }
    })
}

fn copy_bytes(values: &[u8]) -> Result<Vec<u8>, OptimizerStateCodecError> {
    let mut copied = empty_vec(values.len())?;
    copied.extend_from_slice(values);
    Ok(copied)
}

fn authenticate_inventory(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
) -> Result<(), OptimizerStateCodecError> {
    if kamerton_tensorpack::verify_record_inventory(
        layout
            .iter()
            .map(|entry| (entry.name(), entry.data_type(), entry.dimensions())),
        records,
    ) {
        Ok(())
    } else {
        Err(OptimizerStateCodecError::StateInventoryMismatch)
    }
}

fn decode_moment(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    descriptor: &ParameterShapeDescriptor,
    index: u64,
    variant: OptimizerVariant,
    kind: OptimizerMomentKind,
) -> Result<OptimizerMomentStorage, OptimizerStateCodecError> {
    if uses_blockwise_q8(variant, descriptor) {
        return decode_q8_moment(layout, records, index, kind);
    }
    let role = match kind {
        OptimizerMomentKind::First => StateRecordRole::Binary32First(index),
        OptimizerMomentKind::Second => StateRecordRole::Binary32Second(index),
    };
    let values = decode_binary32(record_for_role(layout, records, role)?)?;
    validate_binary32_moment(&values, kind)?;
    Ok(OptimizerMomentStorage::binary32(values))
}

fn decode_q8_moment(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    index: u64,
    kind: OptimizerMomentKind,
) -> Result<OptimizerMomentStorage, OptimizerStateCodecError> {
    let (code_role, scale_role) = match kind {
        OptimizerMomentKind::First => (
            StateRecordRole::Q8FirstCode(index),
            StateRecordRole::Q8FirstScale(index),
        ),
        OptimizerMomentKind::Second => (
            StateRecordRole::Q8SecondCode(index),
            StateRecordRole::Q8SecondScale(index),
        ),
    };
    let codes = copy_bytes(record_for_role(layout, records, code_role)?.payload())?;
    let scales = decode_binary32(record_for_role(layout, records, scale_role)?)?;
    validate_q8_blocks(&codes, &scales, kind)?;
    Ok(OptimizerMomentStorage::blockwise_q8(kind, codes, scales))
}

fn decode_ages(
    plan: &ParameterShapePlan,
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
) -> Result<UpdateCohortAgeState, OptimizerStateCodecError> {
    let first = decode_binary32(record_for_role(
        layout,
        records,
        StateRecordRole::FirstBetaProduct,
    )?)?;
    let second = decode_binary32(record_for_role(
        layout,
        records,
        StateRecordRole::SecondBetaProduct,
    )?)?;
    let update_record = record_for_role(layout, records, StateRecordRole::UpdateCount)?;
    let update_bytes: [u8; 8] = update_record
        .payload()
        .try_into()
        .map_err(|_| OptimizerStateCodecError::StateInventoryMismatch)?;
    let ages =
        UpdateCohortAgeState::from_persisted(first, second, u64::from_le_bytes(update_bytes));
    validate_ages(plan, &ages)?;
    Ok(ages)
}

fn decode_binary32(record: &TensorRecord) -> Result<Vec<f32>, OptimizerStateCodecError> {
    kamerton_tensorpack::decode_binary32_payload(record.payload()).map_err(|error| match error {
        kamerton_tensorpack::Binary32PayloadDecodeError::UnalignedByteCount => {
            OptimizerStateCodecError::StateInventoryMismatch
        }
        kamerton_tensorpack::Binary32PayloadDecodeError::AllocationFailed => {
            OptimizerStateCodecError::AllocationFailed
        }
    })
}

fn record_for_role<'record>(
    layout: &[StateRecordLayout],
    records: &'record [TensorRecord],
    role: StateRecordRole,
) -> Result<&'record TensorRecord, OptimizerStateCodecError> {
    let index = layout
        .iter()
        .position(|entry| entry.role() == role)
        .ok_or(OptimizerStateCodecError::StateInventoryMismatch)?;
    records
        .get(index)
        .ok_or(OptimizerStateCodecError::StateInventoryMismatch)
}

fn empty_parameter_states(
    count: u64,
) -> Result<Vec<OptimizerParameterMomentState>, OptimizerStateCodecError> {
    let count =
        usize::try_from(count).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    empty_vec(count)
}

fn empty_vec<T>(capacity: usize) -> Result<Vec<T>, OptimizerStateCodecError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    Ok(values)
}
