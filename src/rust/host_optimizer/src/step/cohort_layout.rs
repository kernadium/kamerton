//! OPT-AGE-001 cohort count derived from the configuration-owned parameter plan.

use crate::configuration::{GraphParameterRole, ParameterShapeDescriptor, ParameterShapePlan};

use super::OptimizerStateError;
pub(super) use super::resident::CohortLayout;

const DESCRIPTORS_PER_BLOCK: u64 = 4;
const TERMINAL_WITHOUT_BIAS: u64 = 3;
const TERMINAL_WITH_BIAS: u64 = 4;

impl CohortLayout {
    pub(super) fn derive(plan: &ParameterShapePlan) -> Result<Self, OptimizerStateError> {
        let (block_count, terminal_count) = block_counts(plan.parameter_count())?;
        let final_normalization_index = 1 + DESCRIPTORS_PER_BLOCK * block_count;
        let input = plan.descriptor(0)?;
        let first_up = plan.descriptor(2)?;
        let final_normalization = plan.descriptor(final_normalization_index)?;
        let output = plan.descriptor(final_normalization_index + 1)?;
        let output_bias = (terminal_count == TERMINAL_WITH_BIAS)
            .then(|| plan.descriptor(plan.parameter_count() - 1))
            .transpose()?;
        validate_bearing_descriptors(
            &input,
            &first_up,
            &final_normalization,
            &output,
            output_bias.as_ref(),
        )?;
        let model_width = input.shape().dimensions()[0];
        let input_width = input.shape().dimensions()[1];
        let intermediate_width = first_up.shape().dimensions()[0];
        let output_width = output.shape().dimensions()[0];
        validate_bearing_dimensions(
            &first_up,
            &final_normalization,
            &output,
            output_bias.as_ref(),
            model_width,
            output_width,
        )?;
        Self::from_widths(
            block_count,
            input_width,
            intermediate_width,
            model_width,
            output_width,
        )
        .map_err(Into::into)
    }
}

fn block_counts(parameter_count: u64) -> Result<(u64, u64), OptimizerStateError> {
    let terminal_count = match parameter_count % DESCRIPTORS_PER_BLOCK {
        0 => TERMINAL_WITH_BIAS,
        TERMINAL_WITHOUT_BIAS => TERMINAL_WITHOUT_BIAS,
        _ => return Err(OptimizerStateError::ParameterPlanMismatch),
    };
    let block_region = parameter_count
        .checked_sub(terminal_count)
        .ok_or(OptimizerStateError::ParameterPlanMismatch)?;
    if block_region < DESCRIPTORS_PER_BLOCK || !block_region.is_multiple_of(DESCRIPTORS_PER_BLOCK) {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    Ok((block_region / DESCRIPTORS_PER_BLOCK, terminal_count))
}

fn validate_bearing_descriptors(
    input: &ParameterShapeDescriptor,
    first_up: &ParameterShapeDescriptor,
    final_normalization: &ParameterShapeDescriptor,
    output: &ParameterShapeDescriptor,
    output_bias: Option<&ParameterShapeDescriptor>,
) -> Result<(), OptimizerStateError> {
    if core_bearing_descriptor_is_invalid(input, first_up, final_normalization, output)
        || output_bias.is_some_and(output_bias_descriptor_is_invalid)
    {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    Ok(())
}

fn core_bearing_descriptor_is_invalid(
    input: &ParameterShapeDescriptor,
    first_up: &ParameterShapeDescriptor,
    final_normalization: &ParameterShapeDescriptor,
    output: &ParameterShapeDescriptor,
) -> bool {
    input.graph_role() != GraphParameterRole::InputProjectionWeight
        || input.shape().rank() != 2
        || first_up.graph_role() != GraphParameterRole::BlockUpProjectionWeight
        || first_up.block_ordinal() != Some(0)
        || first_up.shape().rank() != 2
        || final_normalization.graph_role() != GraphParameterRole::FinalNormalizationScale
        || final_normalization.shape().rank() != 1
        || output.graph_role() != GraphParameterRole::OutputProjectionWeight
        || output.shape().rank() != 2
}

fn output_bias_descriptor_is_invalid(descriptor: &ParameterShapeDescriptor) -> bool {
    descriptor.graph_role() != GraphParameterRole::OutputProjectionBias
        || descriptor.shape().rank() != 1
}

fn validate_bearing_dimensions(
    first_up: &ParameterShapeDescriptor,
    final_normalization: &ParameterShapeDescriptor,
    output: &ParameterShapeDescriptor,
    output_bias: Option<&ParameterShapeDescriptor>,
    model_width: u64,
    output_width: u64,
) -> Result<(), OptimizerStateError> {
    let invalid = first_up.shape().dimensions()[1] != model_width
        || final_normalization.shape().dimensions()[0] != model_width
        || output.shape().dimensions()[1] != model_width
        || output_bias.is_some_and(|descriptor| descriptor.shape().dimensions()[0] != output_width);
    if invalid {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    Ok(())
}
