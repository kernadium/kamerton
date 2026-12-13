//! Complete streaming authentication of one parameter generation.

use crate::configuration::ParameterShapePlan;
use crate::data_type::validate_binary32_finite;
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::{OptimizerParameterSource, OptimizerStateError};

const VALIDATION_BLOCK_SIZE: usize = 1024;

pub(super) fn authenticate_headers(
    plan: &ParameterShapePlan,
    source: &dyn OptimizerParameterSource,
) -> Result<String, OptimizerStateError> {
    let initial_count = source.parameter_count()?;
    if initial_count != plan.parameter_count() {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    let initial_generation = source.parameter_generation_id()?;
    require_generation_id(&initial_generation)?;
    for index in 0..plan.parameter_count() {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStateError::ParameterPlanMismatch);
        }
    }
    Ok(initial_generation)
}

pub(super) fn authenticate(
    plan: &ParameterShapePlan,
    source: &dyn OptimizerParameterSource,
) -> Result<String, OptimizerStateError> {
    let initial_generation = authenticate_headers(plan, source)?;
    let initial_count = plan.parameter_count();
    let mut validation_buffer = [f32::NAN; VALIDATION_BLOCK_SIZE];
    for index in 0..initial_count {
        let expected = plan.descriptor(index)?;
        validate_values(
            source,
            index,
            expected.shape().element_count(),
            &mut validation_buffer,
        )?;
    }
    let final_generation = source.parameter_generation_id()?;
    require_generation_id(&final_generation)?;
    if source.parameter_count()? != initial_count || final_generation != initial_generation {
        return Err(OptimizerStateError::ParameterSourceChanged);
    }
    Ok(initial_generation)
}

fn validate_values(
    source: &dyn OptimizerParameterSource,
    parameter_index: u64,
    element_count: u64,
    validation_buffer: &mut [f32; VALIDATION_BLOCK_SIZE],
) -> Result<(), OptimizerStateError> {
    let mut offset = 0_u64;
    while offset < element_count {
        let remaining = element_count - offset;
        let count = usize::try_from(remaining.min(VALIDATION_BLOCK_SIZE as u64))
            .map_err(|_| OptimizerStateError::ExtentUnrepresentable)?;
        let block = &mut validation_buffer[..count];
        block.fill(f32::NAN);
        source.copy_parameter_block(parameter_index, offset, block)?;
        for value in block.iter().copied() {
            validate_binary32_finite(value)
                .map_err(|_| OptimizerStateError::NonFiniteParameterValue)?;
        }
        offset = offset
            .checked_add(count as u64)
            .ok_or(OptimizerStateError::ExtentUnrepresentable)?;
    }
    Ok(())
}

fn require_generation_id(value: &str) -> Result<(), OptimizerStateError> {
    if !is_lowercase_sha256_hex(value) {
        return Err(OptimizerStateError::InvalidParameterGenerationId);
    }
    Ok(())
}
