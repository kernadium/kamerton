//! Disjoint slice splitting and dispatch into the shared per-range AdamW step core.

use crate::configuration::ParameterShapeDescriptor;

use super::super::step_range::{
    Binary32RangeRead, Binary32RangeWrite, Q8_BLOCK_ELEMENTS, Q8BlockRead, Q8BlockWrite,
    RangeGradients, StepRangeContext, apply_binary32_range, apply_q8_block,
    range_has_active_element,
};
use super::super::{OptimizerParameterMomentState, OptimizerStepError};

pub(super) struct Q8ReadView<'work> {
    pub(super) first_codes: &'work [u8],
    pub(super) first_scales: &'work [f32],
    pub(super) second_codes: &'work [u8],
    pub(super) second_scales: &'work [f32],
}

pub(super) struct Q8WriteView<'work> {
    pub(super) first_codes: &'work mut [u8],
    pub(super) first_scales: &'work mut [f32],
    pub(super) second_codes: &'work mut [u8],
    pub(super) second_scales: &'work mut [f32],
}

pub(super) struct Binary32MomentViews<'work> {
    pub(super) current_first: &'work [f32],
    pub(super) current_second: &'work [f32],
    pub(super) next_first: &'work mut [f32],
    pub(super) next_second: &'work mut [f32],
}

pub(super) enum MomentSlice<'work> {
    Binary32(Binary32MomentViews<'work>),
    BlockwiseQ8 {
        read: Q8ReadView<'work>,
        write: Q8WriteView<'work>,
    },
}

pub(super) struct WorkSlice<'work> {
    pub(super) descriptor: ParameterShapeDescriptor,
    pub(super) element_offset: u64,
    pub(super) current_parameters: &'work [f32],
    pub(super) gradients: &'work [f32],
    pub(super) next_parameters: &'work mut [f32],
    pub(super) moments: MomentSlice<'work>,
}

pub(super) struct Binary32ParameterSplit<'work> {
    pub(super) descriptor: &'work ParameterShapeDescriptor,
    pub(super) current_parameters: &'work [f32],
    pub(super) gradients: &'work [f32],
    pub(super) current_state: &'work OptimizerParameterMomentState,
    pub(super) next_parameters: &'work mut [f32],
    pub(super) next_first: &'work mut [f32],
    pub(super) next_second: &'work mut [f32],
    pub(super) target_chunk: usize,
}

pub(super) struct Q8ParameterSplit<'work> {
    pub(super) descriptor: &'work ParameterShapeDescriptor,
    pub(super) current_parameters: &'work [f32],
    pub(super) gradients: &'work [f32],
    pub(super) current_state: &'work OptimizerParameterMomentState,
    pub(super) next_parameters: &'work mut [f32],
    pub(super) write: Q8WriteView<'work>,
    pub(super) target_chunk: usize,
}

pub(super) fn split_binary32_parameter<'work>(
    split: Binary32ParameterSplit<'work>,
    slices: &mut Vec<WorkSlice<'work>>,
) -> Result<(), OptimizerStepError> {
    let current_first = split
        .current_state
        .first_moment()
        .binary32_values()
        .ok_or(OptimizerStepError::InvalidNumericDomain("first moment"))?;
    let current_second = split
        .current_state
        .second_moment()
        .binary32_values()
        .ok_or(OptimizerStepError::InvalidNumericDomain("second moment"))?;
    let mut offset = 0usize;
    for ((next_parameter, next_first), next_second) in split
        .next_parameters
        .chunks_mut(split.target_chunk)
        .zip(split.next_first.chunks_mut(split.target_chunk))
        .zip(split.next_second.chunks_mut(split.target_chunk))
    {
        let count = next_parameter.len();
        slices.push(WorkSlice {
            descriptor: split.descriptor.clone(),
            element_offset: offset as u64,
            current_parameters: &split.current_parameters[offset..offset + count],
            gradients: &split.gradients[offset..offset + count],
            next_parameters: next_parameter,
            moments: MomentSlice::Binary32(Binary32MomentViews {
                current_first: &current_first[offset..offset + count],
                current_second: &current_second[offset..offset + count],
                next_first,
                next_second,
            }),
        });
        offset += count;
    }
    Ok(())
}

pub(super) fn split_q8_parameter<'work>(
    split: Q8ParameterSplit<'work>,
    slices: &mut Vec<WorkSlice<'work>>,
) -> Result<(), OptimizerStepError> {
    let current_first_codes = split
        .current_state
        .first_moment()
        .blockwise_q8_codes()
        .ok_or(OptimizerStepError::InvalidNumericDomain("first q8 codes"))?;
    let current_first_scales = split
        .current_state
        .first_moment()
        .blockwise_q8_scales()
        .ok_or(OptimizerStepError::InvalidNumericDomain("first q8 scales"))?;
    let current_second_codes = split
        .current_state
        .second_moment()
        .blockwise_q8_codes()
        .ok_or(OptimizerStepError::InvalidNumericDomain("second q8 codes"))?;
    let current_second_scales = split
        .current_state
        .second_moment()
        .blockwise_q8_scales()
        .ok_or(OptimizerStepError::InvalidNumericDomain("second q8 scales"))?;
    let scale_chunk = split.target_chunk / Q8_BLOCK_ELEMENTS;
    let mut element_offset = 0usize;
    let mut block_offset = 0usize;
    for (
        (((next_parameter, next_first_codes), next_first_scales), next_second_codes),
        next_second_scales,
    ) in split
        .next_parameters
        .chunks_mut(split.target_chunk)
        .zip(split.write.first_codes.chunks_mut(split.target_chunk))
        .zip(split.write.first_scales.chunks_mut(scale_chunk))
        .zip(split.write.second_codes.chunks_mut(split.target_chunk))
        .zip(split.write.second_scales.chunks_mut(scale_chunk))
    {
        let count = next_parameter.len();
        let blocks = next_first_scales.len();
        slices.push(WorkSlice {
            descriptor: split.descriptor.clone(),
            element_offset: element_offset as u64,
            current_parameters: &split.current_parameters[element_offset..element_offset + count],
            gradients: &split.gradients[element_offset..element_offset + count],
            next_parameters: next_parameter,
            moments: MomentSlice::BlockwiseQ8 {
                read: Q8ReadView {
                    first_codes: &current_first_codes[element_offset..element_offset + count],
                    first_scales: &current_first_scales[block_offset..block_offset + blocks],
                    second_codes: &current_second_codes[element_offset..element_offset + count],
                    second_scales: &current_second_scales[block_offset..block_offset + blocks],
                },
                write: Q8WriteView {
                    first_codes: next_first_codes,
                    first_scales: next_first_scales,
                    second_codes: next_second_codes,
                    second_scales: next_second_scales,
                },
            },
        });
        element_offset += count;
        block_offset += blocks;
    }
    Ok(())
}

pub(super) fn process_work_slice(
    context: &StepRangeContext<'_>,
    slice: WorkSlice<'_>,
) -> Result<(), OptimizerStepError> {
    match slice.moments {
        MomentSlice::Binary32(moments) => apply_binary32_range(
            context,
            &slice.descriptor,
            slice.element_offset,
            Binary32RangeRead {
                current_parameters: slice.current_parameters,
                current_first: moments.current_first,
                current_second: moments.current_second,
            },
            RangeGradients::Active(slice.gradients),
            Binary32RangeWrite {
                next_parameters: slice.next_parameters,
                next_first: moments.next_first,
                next_second: moments.next_second,
            },
        ),
        MomentSlice::BlockwiseQ8 { read, write } => {
            for block_index in 0..read.first_scales.len() {
                let start = block_index * Q8_BLOCK_ELEMENTS;
                let stop = (start + Q8_BLOCK_ELEMENTS).min(slice.current_parameters.len());
                let count = stop - start;
                let block_offset = slice
                    .element_offset
                    .checked_add(start as u64)
                    .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
                let range_gradients =
                    if range_has_active_element(context, &slice.descriptor, block_offset, count)? {
                        RangeGradients::Active(&slice.gradients[start..stop])
                    } else {
                        RangeGradients::AllFrozen
                    };
                apply_q8_block(
                    context,
                    &slice.descriptor,
                    block_offset,
                    Q8BlockRead {
                        current_parameters: &slice.current_parameters[start..stop],
                        first_codes: &read.first_codes[start..stop],
                        first_scale: read.first_scales[block_index],
                        second_codes: &read.second_codes[start..stop],
                        second_scale: read.second_scales[block_index],
                    },
                    range_gradients,
                    Q8BlockWrite {
                        next_parameters: &mut slice.next_parameters[start..stop],
                        first_codes: &mut write.first_codes[start..stop],
                        first_scale: &mut write.first_scales[block_index],
                        second_codes: &mut write.second_codes[start..stop],
                        second_scale: &mut write.second_scales[block_index],
                    },
                )?;
            }
            Ok(())
        }
    }
}
