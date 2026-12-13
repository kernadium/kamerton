//! Checked target extents and fallible candidate reservations.

use std::alloc::Layout;

use crate::configuration::{OptimizerVariant, ParameterShapePlan};

use super::resident::{scale_count, uses_blockwise_q8};
use super::{OptimizerParameterMomentState, OptimizerStateError};

pub(super) fn preflight(
    variant: OptimizerVariant,
    plan: &ParameterShapePlan,
    cohort_count: u64,
) -> Result<(), OptimizerStateError> {
    require_layout::<OptimizerParameterMomentState>(plan.parameter_count())?;
    require_layout::<f32>(cohort_count)?;
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let element_count = descriptor.shape().element_count();
        if uses_blockwise_q8(variant, &descriptor) {
            require_layout::<u8>(element_count)?;
            require_layout::<f32>(scale_count(element_count))?;
        } else {
            require_layout::<f32>(element_count)?;
        }
    }
    Ok(())
}

pub(super) fn empty_vec<T>(length: u64) -> Result<Vec<T>, OptimizerStateError> {
    let length = require_layout::<T>(length)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| OptimizerStateError::AllocationFailed)?;
    Ok(values)
}

pub(super) fn filled_vec<T: Clone>(length: u64, value: T) -> Result<Vec<T>, OptimizerStateError> {
    let length = require_layout::<T>(length)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| OptimizerStateError::AllocationFailed)?;
    values.resize(length, value);
    Ok(values)
}

fn require_layout<T>(length: u64) -> Result<usize, OptimizerStateError> {
    let length = usize::try_from(length).map_err(|_| OptimizerStateError::ExtentUnrepresentable)?;
    Layout::array::<T>(length).map_err(|_| OptimizerStateError::ExtentUnrepresentable)?;
    Ok(length)
}
