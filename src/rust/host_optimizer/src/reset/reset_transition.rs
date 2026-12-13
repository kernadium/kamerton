//! Private parameter, moment, and cohort-product reset transition.

use crate::configuration::{ParameterShapeDescriptor, ParameterShapePlan};

use super::reset::{AuthenticatedResetSlice, replacement_value};
use super::resident::BLOCKWISE_Q8_BLOCK_SIZE;
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerParameterSource, OptimizerParameterUpdateTransaction,
    OptimizerResetError, OptimizerState, UpdateCohortAgeState, decode_q8_moment_block,
    encode_q8_moment_block,
};

pub(super) struct ResetTransition {
    pub(super) entries: Vec<OptimizerParameterMomentState>,
    pub(super) cohort_ages: UpdateCohortAgeState,
}

pub(super) fn apply_reset_transition(
    plan: &ParameterShapePlan,
    parameter_source: &dyn OptimizerParameterSource,
    current_state: &OptimizerState,
    slices: &[AuthenticatedResetSlice],
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
) -> Result<ResetTransition, OptimizerResetError> {
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| OptimizerResetError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        stream_parameter(
            parameter_source,
            transaction,
            parameter_index,
            &descriptor,
            slices,
        )?;
        let current = current_state
            .parameter_states()
            .get(
                usize::try_from(parameter_index)
                    .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?,
            )
            .ok_or(OptimizerResetError::InvalidMaterial("state inventory"))?;
        entries.push(OptimizerParameterMomentState::new(
            descriptor.clone(),
            reset_moment(
                &descriptor,
                current.first_moment(),
                OptimizerMomentKind::First,
                slices,
            )?,
            reset_moment(
                &descriptor,
                current.second_moment(),
                OptimizerMomentKind::Second,
                slices,
            )?,
        ));
    }
    Ok(ResetTransition {
        entries,
        cohort_ages: reset_cohort_products(current_state.cohort_ages(), slices)?,
    })
}

fn stream_parameter(
    source: &dyn OptimizerParameterSource,
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
    parameter_index: u64,
    descriptor: &ParameterShapeDescriptor,
    slices: &[AuthenticatedResetSlice],
) -> Result<(), OptimizerResetError> {
    let mut scratch = [f32::NAN; 256];
    let mut offset = 0_u64;
    while offset < descriptor.shape().element_count() {
        let remaining = descriptor.shape().element_count() - offset;
        let count = usize::try_from(remaining.min(scratch.len() as u64))
            .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
        let block = &mut scratch[..count];
        block.fill(f32::NAN);
        source.copy_parameter_block(parameter_index, offset, block)?;
        for (block_offset, value) in block.iter_mut().enumerate() {
            let element = offset
                .checked_add(block_offset as u64)
                .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
            if let Some(replacement) = replacement_value(descriptor, element, slices) {
                *value = replacement;
            }
        }
        transaction.write_parameter_block(parameter_index, offset, block)?;
        offset = offset
            .checked_add(count as u64)
            .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
    }
    Ok(())
}

fn reset_moment(
    descriptor: &ParameterShapeDescriptor,
    current: &OptimizerMomentStorage,
    kind: OptimizerMomentKind,
    slices: &[AuthenticatedResetSlice],
) -> Result<OptimizerMomentStorage, OptimizerResetError> {
    match current.storage_kind() {
        OptimizerMomentStorageKind::Binary32 => {
            let mut values = current
                .binary32_values()
                .ok_or(OptimizerResetError::InvalidMaterial("binary32 moment"))?
                .to_vec();
            for (index, value) in values.iter_mut().enumerate() {
                if replacement_value(descriptor, index as u64, slices).is_some() {
                    *value = 0.0;
                }
            }
            Ok(OptimizerMomentStorage::binary32(values))
        }
        OptimizerMomentStorageKind::BlockwiseQ8 => reset_q8(descriptor, current, kind, slices),
    }
}

fn reset_q8(
    descriptor: &ParameterShapeDescriptor,
    current: &OptimizerMomentStorage,
    kind: OptimizerMomentKind,
    slices: &[AuthenticatedResetSlice],
) -> Result<OptimizerMomentStorage, OptimizerResetError> {
    if current.blockwise_q8_moment_kind() != Some(kind) {
        return Err(OptimizerResetError::InvalidMaterial("q8 moment role"));
    }
    let mut codes = current
        .blockwise_q8_codes()
        .ok_or(OptimizerResetError::InvalidMaterial("q8 codes"))?
        .to_vec();
    let mut scales = current
        .blockwise_q8_scales()
        .ok_or(OptimizerResetError::InvalidMaterial("q8 scales"))?
        .to_vec();
    let block_size = usize::try_from(BLOCKWISE_Q8_BLOCK_SIZE)
        .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
    let mut logical = [0.0_f32; 256];
    for (block_number, scale) in scales.iter_mut().enumerate() {
        let start = block_number
            .checked_mul(block_size)
            .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
        let stop = start
            .checked_add(block_size)
            .map(|value| value.min(codes.len()))
            .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
        if !range_contains_reset(descriptor, start, stop, slices) {
            continue;
        }
        let block = codes
            .get_mut(start..stop)
            .ok_or(OptimizerResetError::InvalidMaterial("q8 block"))?;
        let decoded = &mut logical[..block.len()];
        decode_q8_moment_block(kind, block, *scale, decoded)?;
        for (offset, value) in decoded.iter_mut().enumerate() {
            if replacement_value(descriptor, (start + offset) as u64, slices).is_some() {
                *value = 0.0;
            }
        }
        *scale = encode_q8_moment_block(kind, decoded, block)?;
    }
    Ok(OptimizerMomentStorage::blockwise_q8(kind, codes, scales))
}

fn range_contains_reset(
    descriptor: &ParameterShapeDescriptor,
    start: usize,
    stop: usize,
    slices: &[AuthenticatedResetSlice],
) -> bool {
    (start..stop).any(|index| replacement_value(descriptor, index as u64, slices).is_some())
}

fn reset_cohort_products(
    current: &UpdateCohortAgeState,
    slices: &[AuthenticatedResetSlice],
) -> Result<UpdateCohortAgeState, OptimizerResetError> {
    let mut first = current.first_beta_product().to_vec();
    let mut second = current.second_beta_product().to_vec();
    for slice in slices {
        let index = usize::try_from(slice.selection.update_cohort_ordinal())
            .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
        *first
            .get_mut(index)
            .ok_or(OptimizerResetError::InvalidSelection)? = 1.0;
        *second
            .get_mut(index)
            .ok_or(OptimizerResetError::InvalidSelection)? = 1.0;
    }
    Ok(UpdateCohortAgeState::from_persisted(
        first,
        second,
        current.update_count(),
    ))
}
