//! Shared per-range Binary32 and BlockwiseQ8 AdamW update core for serial and parallel steps.

use crate::configuration::{OptimizerConfiguration, ParameterShapeDescriptor};
use crate::data_type::validate_binary32_finite;

use super::adamw_update::{AdamWElementInput, AdamWElementUpdate, apply_adamw};
use super::cohort_layout::CohortLayout;
use super::resident::BLOCKWISE_Q8_BLOCK_SIZE;
use super::state_validation::{validate_binary32_moment, validate_q8_blocks};
use super::{
    OptimizerFreezeSelection, OptimizerMomentKind, OptimizerStepError, UpdateCohortAgeState,
    decode_q8_moment_block, encode_q8_moment_block,
};

pub(super) const Q8_BLOCK_ELEMENTS: usize = BLOCKWISE_Q8_BLOCK_SIZE as usize;

pub(super) struct StepRangeContext<'input> {
    pub(super) layout: CohortLayout,
    pub(super) configuration: &'input OptimizerConfiguration,
    pub(super) next_ages: &'input UpdateCohortAgeState,
    pub(super) freeze_selection: &'input OptimizerFreezeSelection,
}

pub(super) enum RangeGradients<'input> {
    AllFrozen,
    Active(&'input [f32]),
}

pub(super) struct Binary32RangeRead<'range> {
    pub(super) current_parameters: &'range [f32],
    pub(super) current_first: &'range [f32],
    pub(super) current_second: &'range [f32],
}

pub(super) struct Binary32RangeWrite<'range> {
    pub(super) next_parameters: &'range mut [f32],
    pub(super) next_first: &'range mut [f32],
    pub(super) next_second: &'range mut [f32],
}

pub(super) struct Q8BlockRead<'range> {
    pub(super) current_parameters: &'range [f32],
    pub(super) first_codes: &'range [u8],
    pub(super) first_scale: f32,
    pub(super) second_codes: &'range [u8],
    pub(super) second_scale: f32,
}

pub(super) struct Q8BlockWrite<'range> {
    pub(super) next_parameters: &'range mut [f32],
    pub(super) first_codes: &'range mut [u8],
    pub(super) first_scale: &'range mut f32,
    pub(super) second_codes: &'range mut [u8],
    pub(super) second_scale: &'range mut f32,
}

pub(super) fn range_has_active_element(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    element_offset: u64,
    element_count: usize,
) -> Result<bool, OptimizerStepError> {
    for local_offset in 0..element_count {
        let element_number = element_offset
            .checked_add(local_offset as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let ordinal = context.layout.cohort_ordinal(descriptor, element_number)?;
        if !context.freeze_selection.is_frozen(ordinal)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn apply_binary32_range(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    element_offset: u64,
    read: Binary32RangeRead<'_>,
    gradients: RangeGradients<'_>,
    write: Binary32RangeWrite<'_>,
) -> Result<(), OptimizerStepError> {
    for element_index in 0..read.current_parameters.len() {
        let element_number = element_offset
            .checked_add(element_index as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let ordinal = context.layout.cohort_ordinal(descriptor, element_number)?;
        if context.freeze_selection.is_frozen(ordinal)? {
            validate_binary32_finite(read.current_parameters[element_index])
                .map_err(|_| OptimizerStepError::NonFinite("master parameter"))?;
            validate_binary32_moment(
                &read.current_first[element_index..element_index + 1],
                OptimizerMomentKind::First,
            )?;
            validate_binary32_moment(
                &read.current_second[element_index..element_index + 1],
                OptimizerMomentKind::Second,
            )?;
            write.next_parameters[element_index] = read.current_parameters[element_index];
            write.next_first[element_index] = read.current_first[element_index];
            write.next_second[element_index] = read.current_second[element_index];
            continue;
        }
        let gradient = match gradients {
            RangeGradients::Active(values) => *values
                .get(element_index)
                .ok_or(OptimizerStepError::InvalidNumericDomain("gradient"))?,
            RangeGradients::AllFrozen => {
                return Err(OptimizerStepError::InvalidNumericDomain("gradient"));
            }
        };
        let update = apply_active_element(
            context,
            descriptor,
            ordinal,
            ActiveElementValues {
                master_parameter: read.current_parameters[element_index],
                gradient,
                first_moment: read.current_first[element_index],
                second_moment: read.current_second[element_index],
            },
        )?;
        write.next_parameters[element_index] = update.master_parameter;
        write.next_first[element_index] = update.first_moment;
        write.next_second[element_index] = update.second_moment;
    }
    Ok(())
}

pub(super) fn apply_q8_block(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    block_offset: u64,
    read: Q8BlockRead<'_>,
    gradients: RangeGradients<'_>,
    write: Q8BlockWrite<'_>,
) -> Result<(), OptimizerStepError> {
    let block_gradients = match gradients {
        RangeGradients::AllFrozen => {
            return copy_frozen_q8_block(context, descriptor, block_offset, read, write);
        }
        RangeGradients::Active(values) => values,
    };
    let count = read.current_parameters.len();
    let mut first_moment_block = [0.0_f32; Q8_BLOCK_ELEMENTS];
    let mut second_moment_block = [0.0_f32; Q8_BLOCK_ELEMENTS];
    decode_q8_moment_block(
        OptimizerMomentKind::First,
        read.first_codes,
        read.first_scale,
        &mut first_moment_block[..count],
    )?;
    decode_q8_moment_block(
        OptimizerMomentKind::Second,
        read.second_codes,
        read.second_scale,
        &mut second_moment_block[..count],
    )?;
    update_q8_active_block(
        context,
        descriptor,
        block_offset,
        Q8ActiveBlockBuffers {
            current_parameters: read.current_parameters,
            gradients: block_gradients,
            next_parameters: write.next_parameters,
            first_moment_block: &mut first_moment_block[..count],
            second_moment_block: &mut second_moment_block[..count],
        },
    )?;
    *write.first_scale = encode_q8_moment_block(
        OptimizerMomentKind::First,
        &first_moment_block[..count],
        write.first_codes,
    )?;
    *write.second_scale = encode_q8_moment_block(
        OptimizerMomentKind::Second,
        &second_moment_block[..count],
        write.second_codes,
    )?;
    Ok(())
}

fn copy_frozen_q8_block(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    block_offset: u64,
    read: Q8BlockRead<'_>,
    write: Q8BlockWrite<'_>,
) -> Result<(), OptimizerStepError> {
    for (local_offset, &value) in read.current_parameters.iter().enumerate() {
        let element_number = block_offset
            .checked_add(local_offset as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let ordinal = context.layout.cohort_ordinal(descriptor, element_number)?;
        if !context.freeze_selection.is_frozen(ordinal)? {
            return Err(OptimizerStepError::InvalidNumericDomain("gradient"));
        }
        validate_binary32_finite(value)
            .map_err(|_| OptimizerStepError::NonFinite("master parameter"))?;
    }
    validate_q8_blocks(
        read.first_codes,
        &[read.first_scale],
        OptimizerMomentKind::First,
    )?;
    validate_q8_blocks(
        read.second_codes,
        &[read.second_scale],
        OptimizerMomentKind::Second,
    )?;
    write
        .next_parameters
        .copy_from_slice(read.current_parameters);
    write.first_codes.copy_from_slice(read.first_codes);
    write.second_codes.copy_from_slice(read.second_codes);
    *write.first_scale = read.first_scale;
    *write.second_scale = read.second_scale;
    Ok(())
}

struct Q8ActiveBlockBuffers<'block> {
    current_parameters: &'block [f32],
    gradients: &'block [f32],
    next_parameters: &'block mut [f32],
    first_moment_block: &'block mut [f32],
    second_moment_block: &'block mut [f32],
}

struct ActiveElementValues {
    master_parameter: f32,
    gradient: f32,
    first_moment: f32,
    second_moment: f32,
}

fn update_q8_active_block(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    block_offset: u64,
    buffers: Q8ActiveBlockBuffers<'_>,
) -> Result<(), OptimizerStepError> {
    for local_offset in 0..buffers.current_parameters.len() {
        let element_number = block_offset
            .checked_add(local_offset as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        let ordinal = context.layout.cohort_ordinal(descriptor, element_number)?;
        if context.freeze_selection.is_frozen(ordinal)? {
            validate_binary32_finite(buffers.current_parameters[local_offset])
                .map_err(|_| OptimizerStepError::NonFinite("master parameter"))?;
            buffers.next_parameters[local_offset] = buffers.current_parameters[local_offset];
            continue;
        }
        let gradient = *buffers
            .gradients
            .get(local_offset)
            .ok_or(OptimizerStepError::InvalidNumericDomain("gradient"))?;
        let update = apply_active_element(
            context,
            descriptor,
            ordinal,
            ActiveElementValues {
                master_parameter: buffers.current_parameters[local_offset],
                gradient,
                first_moment: buffers.first_moment_block[local_offset],
                second_moment: buffers.second_moment_block[local_offset],
            },
        )?;
        buffers.next_parameters[local_offset] = update.master_parameter;
        buffers.first_moment_block[local_offset] = update.first_moment;
        buffers.second_moment_block[local_offset] = update.second_moment;
    }
    Ok(())
}

fn apply_active_element(
    context: &StepRangeContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    cohort_ordinal: u64,
    values: ActiveElementValues,
) -> Result<AdamWElementUpdate, OptimizerStepError> {
    let cohort_index =
        usize::try_from(cohort_ordinal).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let first_beta_product = *context
        .next_ages
        .first_beta_product()
        .get(cohort_index)
        .ok_or(OptimizerStepError::InvalidNumericDomain("first product"))?;
    let second_beta_product = *context
        .next_ages
        .second_beta_product()
        .get(cohort_index)
        .ok_or(OptimizerStepError::InvalidNumericDomain("second product"))?;
    apply_adamw(
        context.configuration,
        descriptor,
        AdamWElementInput {
            master_parameter: values.master_parameter,
            gradient: values.gradient,
            first_moment: values.first_moment,
            second_moment: values.second_moment,
            first_beta_product,
            second_beta_product,
        },
    )
}
