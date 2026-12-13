//! Complete semantic validation shared by optimizer-state load and dump routes.

use crate::configuration::{OptimizerVariant, ParameterShapeDescriptor, ParameterShapePlan};

use super::cohort_layout::CohortLayout;
use super::q8_codebook::{SIGNED_ZERO_CODE, UNSIGNED_ZERO_CODE, authenticate_q8_codebooks};
use super::resident::{BLOCKWISE_Q8_BLOCK_SIZE, scale_count, uses_blockwise_q8};
use super::state_layout::{StateRecordLayout, StateRecordRole};
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind, OptimizerState,
    OptimizerStateCodecError, UpdateCohortAgeState,
};

pub(super) fn validate_state_headers(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    generation_id: &str,
    state: &OptimizerState,
) -> Result<(), OptimizerStateCodecError> {
    if state.optimizer_variant() != variant {
        return Err(OptimizerStateCodecError::OptimizerVariantMismatch);
    }
    if state.parameter_generation_id() != generation_id {
        return Err(OptimizerStateCodecError::ParameterGenerationMismatch);
    }
    let expected_count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if state.parameter_states().len() != expected_count {
        return Err(OptimizerStateCodecError::StateInventoryMismatch);
    }
    for parameter_index in 0..plan.parameter_count() {
        let index = usize::try_from(parameter_index)
            .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
        let expected = plan.descriptor(parameter_index)?;
        let observed = state
            .parameter_states()
            .get(index)
            .ok_or(OptimizerStateCodecError::StateInventoryMismatch)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStateCodecError::StateInventoryMismatch);
        }
    }
    Ok(())
}

pub(super) fn validate_state(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    generation_id: &str,
    state: &OptimizerState,
) -> Result<(), OptimizerStateCodecError> {
    validate_state_headers(plan, variant, generation_id, state)?;
    authenticate_codebooks_for_plan(plan, variant)?;
    for parameter_index in 0..plan.parameter_count() {
        validate_parameter_moments(plan, variant, state, parameter_index)?;
    }
    validate_ages(plan, state.cohort_ages())
}

pub(super) fn validate_binary32_moment(
    values: &[f32],
    kind: OptimizerMomentKind,
) -> Result<(), OptimizerStateCodecError> {
    for value in values {
        if !value.is_finite() {
            return Err(OptimizerStateCodecError::NonFiniteStateValue);
        }
        if kind == OptimizerMomentKind::Second && *value < 0.0 {
            return Err(OptimizerStateCodecError::InvalidStateValue);
        }
    }
    Ok(())
}

pub(super) fn validate_q8_blocks(
    codes: &[u8],
    scales: &[f32],
    kind: OptimizerMomentKind,
) -> Result<(), OptimizerStateCodecError> {
    let block_size = usize::try_from(BLOCKWISE_Q8_BLOCK_SIZE)
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    for (block_number, scale) in scales.iter().copied().enumerate() {
        validate_scale(scale)?;
        let start = block_number
            .checked_mul(block_size)
            .ok_or(OptimizerStateCodecError::ResourceBudgetOverflow)?;
        let stop = start
            .checked_add(block_size)
            .map(|value| value.min(codes.len()))
            .ok_or(OptimizerStateCodecError::ResourceBudgetOverflow)?;
        let block = codes
            .get(start..stop)
            .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
        validate_q8_block(block, scale, kind)?;
    }
    Ok(())
}

pub(super) fn validate_ages(
    plan: &ParameterShapePlan,
    ages: &UpdateCohortAgeState,
) -> Result<(), OptimizerStateCodecError> {
    let cohort_count = CohortLayout::derive(plan)?.cohort_count;
    require_length(ages.first_beta_product().len(), cohort_count)?;
    require_length(ages.second_beta_product().len(), cohort_count)?;
    validate_products(ages.first_beta_product())?;
    validate_products(ages.second_beta_product())
}

pub(super) fn authenticate_codebooks_when_required(
    layout: &[StateRecordLayout],
) -> Result<(), OptimizerStateCodecError> {
    if layout.iter().any(|entry| {
        matches!(
            entry.role(),
            StateRecordRole::Q8FirstCode(_) | StateRecordRole::Q8SecondCode(_)
        )
    }) {
        authenticate_q8_codebooks()?;
    }
    Ok(())
}

fn validate_parameter_moments(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    state: &OptimizerState,
    parameter_index: u64,
) -> Result<(), OptimizerStateCodecError> {
    let index = usize::try_from(parameter_index)
        .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    let expected = plan.descriptor(parameter_index)?;
    let observed = state
        .parameter_states()
        .get(index)
        .ok_or(OptimizerStateCodecError::StateInventoryMismatch)?;
    validate_moment(
        observed.first_moment(),
        &expected,
        variant,
        OptimizerMomentKind::First,
    )?;
    validate_moment(
        observed.second_moment(),
        &expected,
        variant,
        OptimizerMomentKind::Second,
    )
}

fn validate_moment(
    storage: &OptimizerMomentStorage,
    descriptor: &ParameterShapeDescriptor,
    variant: OptimizerVariant,
    kind: OptimizerMomentKind,
) -> Result<(), OptimizerStateCodecError> {
    if uses_blockwise_q8(variant, descriptor) {
        return validate_q8_moment(storage, descriptor, kind);
    }
    if storage.storage_kind() != OptimizerMomentStorageKind::Binary32 {
        return Err(OptimizerStateCodecError::StateRepresentationMismatch);
    }
    let values = storage
        .binary32_values()
        .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    require_length(values.len(), descriptor.shape().element_count())?;
    validate_binary32_moment(values, kind)
}

fn validate_q8_moment(
    storage: &OptimizerMomentStorage,
    descriptor: &ParameterShapeDescriptor,
    kind: OptimizerMomentKind,
) -> Result<(), OptimizerStateCodecError> {
    if storage.storage_kind() != OptimizerMomentStorageKind::BlockwiseQ8
        || storage.blockwise_q8_moment_kind() != Some(kind)
    {
        return Err(OptimizerStateCodecError::StateRepresentationMismatch);
    }
    let codes = storage
        .blockwise_q8_codes()
        .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    let scales = storage
        .blockwise_q8_scales()
        .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    require_length(codes.len(), descriptor.shape().element_count())?;
    require_length(
        scales.len(),
        scale_count(descriptor.shape().element_count()),
    )?;
    validate_q8_blocks(codes, scales, kind)
}

fn validate_scale(scale: f32) -> Result<(), OptimizerStateCodecError> {
    if !scale.is_finite() {
        return Err(OptimizerStateCodecError::NonFiniteStateValue);
    }
    if scale.to_bits() & 0x8000_0000 != 0 {
        return Err(OptimizerStateCodecError::InvalidStateValue);
    }
    Ok(())
}

fn validate_q8_block(
    codes: &[u8],
    scale: f32,
    kind: OptimizerMomentKind,
) -> Result<(), OptimizerStateCodecError> {
    let zero_code = if kind == OptimizerMomentKind::First {
        SIGNED_ZERO_CODE
    } else {
        UNSIGNED_ZERO_CODE
    };
    let valid = if scale.to_bits() == 0 {
        codes.iter().all(|code| *code == zero_code)
    } else if kind == OptimizerMomentKind::First {
        codes.iter().any(|code| *code == 0 || *code == u8::MAX)
    } else {
        codes.contains(&u8::MAX)
    };
    if !valid {
        return Err(OptimizerStateCodecError::InvalidStateValue);
    }
    Ok(())
}

fn validate_products(values: &[f32]) -> Result<(), OptimizerStateCodecError> {
    for value in values {
        if !value.is_finite() {
            return Err(OptimizerStateCodecError::NonFiniteStateValue);
        }
        if !(0.0..=1.0).contains(value) || value.to_bits() == 0x8000_0000 {
            return Err(OptimizerStateCodecError::InvalidStateValue);
        }
    }
    Ok(())
}

fn authenticate_codebooks_for_plan(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
) -> Result<(), OptimizerStateCodecError> {
    for index in 0..plan.parameter_count() {
        if uses_blockwise_q8(variant, &plan.descriptor(index)?) {
            return authenticate_q8_codebooks();
        }
    }
    Ok(())
}

fn require_length(actual: usize, expected: u64) -> Result<(), OptimizerStateCodecError> {
    let actual =
        u64::try_from(actual).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if actual != expected {
        return Err(OptimizerStateCodecError::StateRepresentationMismatch);
    }
    Ok(())
}
