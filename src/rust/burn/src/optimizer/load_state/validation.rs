//! Exact TensorPack inventory, resource, and numeric validation for rust_burn optimizer state.

use kamerton_dtypes::{
    BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind, validate_blockwise_q8_block,
};
use kamerton_tensorpack::{
    TensorPackResourceBudget, TensorRecord, exact_tensorpack_resource_budget,
};

use super::super::{
    OptimizerMomentState, OptimizerState, OptimizerStateLoadError, OptimizerStateTensor,
    OptimizerStateTensorDescriptor, authenticated_codebook,
};

#[derive(Clone, Copy)]
enum Binary32Domain {
    Finite,
    Nonnegative,
    UnitInterval,
}

pub(crate) fn authenticate_optimizer_state_records<Allocation>(
    state: &OptimizerState<Allocation>,
    records: &[TensorRecord],
) -> Result<u64, OptimizerStateLoadError> {
    if optimizer_state_descriptors(state)?.len() != records.len() {
        return Err(OptimizerStateLoadError::InventoryMismatch);
    }
    authenticate_q8_codebooks(state)?;
    for parameter in state.parameter_states() {
        authenticate_moment(
            parameter.first_moment(),
            BlockwiseQ8MomentKind::First,
            records,
        )?;
        authenticate_moment(
            parameter.second_moment(),
            BlockwiseQ8MomentKind::Second,
            records,
        )?;
    }
    let ages = state.cohort_ages();
    authenticate_binary32(
        ages.first_beta_product(),
        record_for_tensor(ages.first_beta_product(), records)?,
        Binary32Domain::UnitInterval,
    )?;
    authenticate_binary32(
        ages.second_beta_product(),
        record_for_tensor(ages.second_beta_product(), records)?,
        Binary32Domain::UnitInterval,
    )?;
    authenticate_update_count(record_for_tensor(ages.update_count(), records)?)
}

pub(crate) fn optimizer_state_tensorpack_budget<Allocation>(
    state: &OptimizerState<Allocation>,
) -> Result<TensorPackResourceBudget, OptimizerStateLoadError> {
    let mut descriptors = optimizer_state_descriptors(state)?;
    descriptors.sort_unstable_by(|left, right| {
        left.canonical_name()
            .as_bytes()
            .cmp(right.canonical_name().as_bytes())
    });
    exact_tensorpack_resource_budget(descriptors.iter().map(|descriptor| {
        (
            descriptor.canonical_name(),
            descriptor.data_type(),
            descriptor.shape().dimensions(),
        )
    }))
    .ok_or(OptimizerStateLoadError::ExtentUnrepresentable)
}

fn optimizer_state_descriptors<Allocation>(
    state: &OptimizerState<Allocation>,
) -> Result<Vec<&OptimizerStateTensorDescriptor>, OptimizerStateLoadError> {
    let capacity = state
        .parameter_states()
        .len()
        .checked_mul(4)
        .and_then(|count| count.checked_add(3))
        .ok_or(OptimizerStateLoadError::ExtentUnrepresentable)?;
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(capacity)
        .map_err(|_error| OptimizerStateLoadError::AllocationFailed)?;
    for parameter in state.parameter_states() {
        append_moment_descriptors(&mut descriptors, parameter.first_moment());
        append_moment_descriptors(&mut descriptors, parameter.second_moment());
    }
    let ages = state.cohort_ages();
    descriptors.extend([
        ages.first_beta_product().descriptor(),
        ages.second_beta_product().descriptor(),
        ages.update_count().descriptor(),
    ]);
    Ok(descriptors)
}

fn authenticate_q8_codebooks<Allocation>(
    state: &OptimizerState<Allocation>,
) -> Result<(), OptimizerStateLoadError> {
    let has_q8 = state.parameter_states().iter().any(|parameter| {
        matches!(
            parameter.first_moment(),
            OptimizerMomentState::BlockwiseQ8(_)
        ) || matches!(
            parameter.second_moment(),
            OptimizerMomentState::BlockwiseQ8(_)
        )
    });
    if has_q8 {
        let _ = authenticated_codebook(BlockwiseQ8MomentKind::First)?;
        let _ = authenticated_codebook(BlockwiseQ8MomentKind::Second)?;
    }
    Ok(())
}

fn append_moment_descriptors<'state, Allocation>(
    descriptors: &mut Vec<&'state OptimizerStateTensorDescriptor>,
    moment: &'state OptimizerMomentState<Allocation>,
) {
    match moment {
        OptimizerMomentState::Binary32(tensor) => descriptors.push(tensor.descriptor()),
        OptimizerMomentState::BlockwiseQ8(moment) => descriptors.extend([
            moment.moment_code().descriptor(),
            moment.moment_scale().descriptor(),
        ]),
    }
}

fn authenticate_moment<Allocation>(
    moment: &OptimizerMomentState<Allocation>,
    kind: BlockwiseQ8MomentKind,
    records: &[TensorRecord],
) -> Result<(), OptimizerStateLoadError> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => authenticate_binary32(
            tensor,
            record_for_tensor(tensor, records)?,
            match kind {
                BlockwiseQ8MomentKind::First => Binary32Domain::Finite,
                BlockwiseQ8MomentKind::Second => Binary32Domain::Nonnegative,
            },
        ),
        OptimizerMomentState::BlockwiseQ8(moment) => authenticate_q8(moment, kind, records),
    }
}

fn authenticate_binary32<Allocation>(
    tensor: &OptimizerStateTensor<Allocation>,
    record: &TensorRecord,
    domain: Binary32Domain,
) -> Result<(), OptimizerStateLoadError> {
    require_descriptor(tensor.descriptor(), record)?;
    let (words, remainder) = record.payload().as_chunks::<4>();
    if words
        .iter()
        .any(|word| !f32::from_le_bytes(*word).is_finite())
    {
        return Err(OptimizerStateLoadError::NonFiniteStateValue);
    }
    if !remainder.is_empty()
        || words
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word)))
            .any(|value| invalid_binary32(value, domain))
    {
        return Err(OptimizerStateLoadError::InvalidNumericDomain(
            "binary32 state",
        ));
    }
    Ok(())
}

fn invalid_binary32(value: f32, domain: Binary32Domain) -> bool {
    match domain {
        Binary32Domain::Finite => !value.is_finite(),
        Binary32Domain::Nonnegative => !value.is_finite() || value.is_sign_negative(),
        Binary32Domain::UnitInterval => {
            !value.is_finite() || value.is_sign_negative() || value > 1.0
        }
    }
}

fn authenticate_q8<Allocation>(
    moment: &super::super::OptimizerBlockwiseQ8MomentState<Allocation>,
    kind: BlockwiseQ8MomentKind,
    records: &[TensorRecord],
) -> Result<(), OptimizerStateLoadError> {
    if moment.moment_kind() != kind {
        return Err(OptimizerStateLoadError::InventoryMismatch);
    }
    let code_tensor = moment.moment_code();
    let scale_tensor = moment.moment_scale();
    let code_record = record_for_tensor(code_tensor, records)?;
    let scale_record = record_for_tensor(scale_tensor, records)?;
    let (scales, remainder) = scale_record.payload().as_chunks::<4>();
    let blocks = code_record.payload().chunks(BLOCKWISE_Q8_BLOCK_SIZE);
    if !remainder.is_empty() || blocks.len() != scales.len() {
        return Err(OptimizerStateLoadError::InventoryMismatch);
    }
    for (codes, scale) in blocks.zip(scales) {
        validate_blockwise_q8_block(kind, codes, f32::from_bits(u32::from_le_bytes(*scale)))
            .map_err(|error| {
                if error == kamerton_dtypes::BlockwiseQ8CodecError::NonFiniteValue {
                    OptimizerStateLoadError::NonFiniteStateValue
                } else {
                    OptimizerStateLoadError::InvalidNumericDomain("blockwise-q8 state")
                }
            })?;
    }
    Ok(())
}

fn authenticate_update_count(record: &TensorRecord) -> Result<u64, OptimizerStateLoadError> {
    let bytes: [u8; 8] = record
        .payload()
        .try_into()
        .map_err(|_error| OptimizerStateLoadError::InventoryMismatch)?;
    Ok(u64::from_le_bytes(bytes))
}

pub(super) fn record_for_tensor<'records, Allocation>(
    tensor: &OptimizerStateTensor<Allocation>,
    records: &'records [TensorRecord],
) -> Result<&'records TensorRecord, OptimizerStateLoadError> {
    let descriptor = tensor.descriptor();
    let index = records
        .binary_search_by(|record| record.name().as_str().cmp(descriptor.canonical_name()))
        .map_err(|_error| OptimizerStateLoadError::InventoryMismatch)?;
    let record = &records[index];
    require_descriptor(descriptor, record)?;
    Ok(record)
}

fn require_descriptor(
    expected: &OptimizerStateTensorDescriptor,
    observed: &TensorRecord,
) -> Result<(), OptimizerStateLoadError> {
    if observed.name().as_str() == expected.canonical_name()
        && observed.data_type() == expected.data_type()
        && observed.shape() == expected.shape()
    {
        Ok(())
    } else {
        Err(OptimizerStateLoadError::InventoryMismatch)
    }
}
