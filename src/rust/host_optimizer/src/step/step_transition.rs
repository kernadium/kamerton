//! Private full-inventory AdamW parameter and moment transition.

use crate::configuration::{OptimizerConfiguration, ParameterShapeDescriptor, ParameterShapePlan};

use super::cohort_layout::CohortLayout;
use super::step_range::{
    Binary32RangeRead, Binary32RangeWrite, Q8_BLOCK_ELEMENTS, Q8BlockRead, Q8BlockWrite,
    RangeGradients, StepRangeContext, apply_binary32_range, apply_q8_block,
    range_has_active_element,
};
use super::{
    OptimizerGradientSource, OptimizerMomentKind, OptimizerMomentStorage,
    OptimizerMomentStorageKind, OptimizerParameterMomentState, OptimizerParameterSource,
    OptimizerParameterUpdateTransaction, OptimizerStepError, OptimizerStepRequest,
    UpdateCohortAgeState,
};

struct ParameterUpdateContext<'input> {
    descriptor: ParameterShapeDescriptor,
    range: StepRangeContext<'input>,
    parameters: &'input dyn OptimizerParameterSource,
    gradients: &'input dyn OptimizerGradientSource,
}

pub(super) fn apply_step_transition(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    request: &OptimizerStepRequest<'_>,
    next_ages: &UpdateCohortAgeState,
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
) -> Result<Vec<OptimizerParameterMomentState>, OptimizerStepError> {
    let layout = CohortLayout::derive(plan)?;
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_count() {
        let state_index = usize::try_from(parameter_index)
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let context = ParameterUpdateContext {
            descriptor: plan.descriptor(parameter_index)?,
            range: StepRangeContext {
                layout,
                configuration,
                next_ages,
                freeze_selection: request.freeze_selection,
            },
            parameters: request.parameter_source,
            gradients: request.gradient_source,
        };
        let current = request
            .optimizer_state
            .parameter_states()
            .get(state_index)
            .ok_or(OptimizerStepError::InvalidNumericDomain("state inventory"))?;
        entries.push(apply_parameter(
            parameter_index,
            &context,
            current,
            transaction,
        )?);
    }
    Ok(entries)
}

fn apply_parameter(
    parameter_index: u64,
    context: &ParameterUpdateContext<'_>,
    current: &OptimizerParameterMomentState,
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
) -> Result<OptimizerParameterMomentState, OptimizerStepError> {
    match (
        current.first_moment().storage_kind(),
        current.second_moment().storage_kind(),
    ) {
        (OptimizerMomentStorageKind::Binary32, OptimizerMomentStorageKind::Binary32) => {
            apply_binary32(parameter_index, context, current, transaction)
        }
        (OptimizerMomentStorageKind::BlockwiseQ8, OptimizerMomentStorageKind::BlockwiseQ8) => {
            apply_q8(parameter_index, context, current, transaction)
        }
        _ => Err(OptimizerStepError::InvalidNumericDomain(
            "moment storage pair",
        )),
    }
}

fn apply_binary32(
    parameter_index: u64,
    context: &ParameterUpdateContext<'_>,
    current: &OptimizerParameterMomentState,
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
) -> Result<OptimizerParameterMomentState, OptimizerStepError> {
    let current_first = current.first_moment().binary32_values().ok_or(
        OptimizerStepError::InvalidNumericDomain("first moment storage"),
    )?;
    let current_second = current.second_moment().binary32_values().ok_or(
        OptimizerStepError::InvalidNumericDomain("second moment storage"),
    )?;
    let mut next_first = allocate_values(current_first.len(), 0.0_f32)?;
    let mut next_second = allocate_values(current_second.len(), 0.0_f32)?;
    let mut current_parameters = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut next_parameters = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut gradients = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut element_offset = 0_u64;
    let element_count = context.descriptor.shape().element_count();
    while element_offset < element_count {
        let count = usize::try_from((element_count - element_offset).min(Q8_BLOCK_ELEMENTS as u64))
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let start = usize::try_from(element_offset)
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let stop = start
            .checked_add(count)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let range_gradients = load_block_inputs(
            parameter_index,
            context,
            element_offset,
            &mut current_parameters[..count],
            &mut gradients[..count],
        )?;
        apply_binary32_range(
            &context.range,
            &context.descriptor,
            element_offset,
            Binary32RangeRead {
                current_parameters: &current_parameters[..count],
                current_first: current_first
                    .get(start..stop)
                    .ok_or(OptimizerStepError::ExtentUnrepresentable)?,
                current_second: current_second
                    .get(start..stop)
                    .ok_or(OptimizerStepError::ExtentUnrepresentable)?,
            },
            range_gradients,
            Binary32RangeWrite {
                next_parameters: &mut next_parameters[..count],
                next_first: next_first
                    .get_mut(start..stop)
                    .ok_or(OptimizerStepError::ExtentUnrepresentable)?,
                next_second: next_second
                    .get_mut(start..stop)
                    .ok_or(OptimizerStepError::ExtentUnrepresentable)?,
            },
        )?;
        transaction.write_parameter_block(
            parameter_index,
            element_offset,
            &next_parameters[..count],
        )?;
        element_offset = element_offset
            .checked_add(count as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    }
    Ok(OptimizerParameterMomentState::new(
        context.descriptor.clone(),
        OptimizerMomentStorage::binary32(next_first),
        OptimizerMomentStorage::binary32(next_second),
    ))
}

struct Q8MomentSlices<'state> {
    first_codes: &'state [u8],
    first_scales: &'state [f32],
    second_codes: &'state [u8],
    second_scales: &'state [f32],
}

impl<'state> Q8MomentSlices<'state> {
    fn from_state(
        current: &'state OptimizerParameterMomentState,
    ) -> Result<Self, OptimizerStepError> {
        Ok(Self {
            first_codes: current
                .first_moment()
                .blockwise_q8_codes()
                .ok_or(OptimizerStepError::InvalidNumericDomain("first q8 codes"))?,
            first_scales: current
                .first_moment()
                .blockwise_q8_scales()
                .ok_or(OptimizerStepError::InvalidNumericDomain("first q8 scales"))?,
            second_codes: current
                .second_moment()
                .blockwise_q8_codes()
                .ok_or(OptimizerStepError::InvalidNumericDomain("second q8 codes"))?,
            second_scales: current
                .second_moment()
                .blockwise_q8_scales()
                .ok_or(OptimizerStepError::InvalidNumericDomain("second q8 scales"))?,
        })
    }
}

fn apply_q8(
    parameter_index: u64,
    context: &ParameterUpdateContext<'_>,
    current: &OptimizerParameterMomentState,
    transaction: &mut dyn OptimizerParameterUpdateTransaction,
) -> Result<OptimizerParameterMomentState, OptimizerStepError> {
    let slices = Q8MomentSlices::from_state(current)?;
    let mut next_first_codes = allocate_values(slices.first_codes.len(), 0_u8)?;
    let mut next_first_scales = allocate_values(slices.first_scales.len(), 0.0_f32)?;
    let mut next_second_codes = allocate_values(slices.second_codes.len(), 0_u8)?;
    let mut next_second_scales = allocate_values(slices.second_scales.len(), 0.0_f32)?;
    let mut current_parameters = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut next_parameters = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut gradients = [0.0_f32; Q8_BLOCK_ELEMENTS];
    for block_number in 0..slices.first_scales.len() {
        let start = block_number
            .checked_mul(Q8_BLOCK_ELEMENTS)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let stop = start
            .checked_add(Q8_BLOCK_ELEMENTS)
            .map(|value| value.min(slices.first_codes.len()))
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let element_offset =
            u64::try_from(start).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let count = stop - start;
        let range_gradients = load_block_inputs(
            parameter_index,
            context,
            element_offset,
            &mut current_parameters[..count],
            &mut gradients[..count],
        )?;
        apply_q8_block(
            &context.range,
            &context.descriptor,
            element_offset,
            Q8BlockRead {
                current_parameters: &current_parameters[..count],
                first_codes: &slices.first_codes[start..stop],
                first_scale: slices.first_scales[block_number],
                second_codes: &slices.second_codes[start..stop],
                second_scale: slices.second_scales[block_number],
            },
            range_gradients,
            Q8BlockWrite {
                next_parameters: &mut next_parameters[..count],
                first_codes: &mut next_first_codes[start..stop],
                first_scale: &mut next_first_scales[block_number],
                second_codes: &mut next_second_codes[start..stop],
                second_scale: &mut next_second_scales[block_number],
            },
        )?;
        transaction.write_parameter_block(
            parameter_index,
            element_offset,
            &next_parameters[..count],
        )?;
    }
    Ok(OptimizerParameterMomentState::new(
        context.descriptor.clone(),
        OptimizerMomentStorage::blockwise_q8(
            OptimizerMomentKind::First,
            next_first_codes,
            next_first_scales,
        ),
        OptimizerMomentStorage::blockwise_q8(
            OptimizerMomentKind::Second,
            next_second_codes,
            next_second_scales,
        ),
    ))
}

fn load_block_inputs<'buffer>(
    parameter_index: u64,
    context: &ParameterUpdateContext<'_>,
    element_offset: u64,
    current_parameters: &mut [f32],
    gradients: &'buffer mut [f32],
) -> Result<RangeGradients<'buffer>, OptimizerStepError> {
    current_parameters.fill(f32::NAN);
    context
        .parameters
        .copy_parameter_block(parameter_index, element_offset, current_parameters)?;
    if range_has_active_element(
        &context.range,
        &context.descriptor,
        element_offset,
        current_parameters.len(),
    )? {
        gradients.fill(f32::NAN);
        context
            .gradients
            .copy_gradient_block(parameter_index, element_offset, gradients)?;
        Ok(RangeGradients::Active(gradients))
    } else {
        Ok(RangeGradients::AllFrozen)
    }
}

pub(crate) fn allocate_values<T: Clone>(
    count: usize,
    value: T,
) -> Result<Vec<T>, OptimizerStepError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    output.resize(count, value);
    Ok(output)
}
