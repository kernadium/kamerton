//! Private OPT-AGE-001 update-cohort product and receipt transition.

use crate::configuration::{OptimizerConfiguration, ParameterShapePlan};

use super::cohort_layout::CohortLayout;
use super::{OptimizerFreezeSelection, OptimizerStepError, UpdateCohortAgeState};

pub(super) fn advance_ages(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    current: &UpdateCohortAgeState,
    freeze_selection: &OptimizerFreezeSelection,
) -> Result<UpdateCohortAgeState, OptimizerStepError> {
    let layout = CohortLayout::derive(plan)?;
    freeze_selection.require_layout(layout)?;
    if current.update_count() == u64::MAX {
        return Err(OptimizerStepError::UpdateCountExhausted);
    }
    let cohort_count = usize::try_from(layout.cohort_count)
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    if current.first_beta_product().len() != cohort_count
        || current.second_beta_product().len() != cohort_count
    {
        return Err(OptimizerStepError::InvalidNumericDomain(
            "cohort product extent",
        ));
    }
    let mut next_first = Vec::new();
    let mut next_second = Vec::new();
    next_first
        .try_reserve_exact(cohort_count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    next_second
        .try_reserve_exact(cohort_count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for cohort_index in 0..cohort_count {
        let ordinal =
            u64::try_from(cohort_index).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let frozen = freeze_selection.is_frozen(ordinal)?;
        next_first.push(if frozen {
            current.first_beta_product()[cohort_index]
        } else {
            multiply_binary32(
                current.first_beta_product()[cohort_index],
                configuration.beta_one(),
            )
        });
        next_second.push(if frozen {
            current.second_beta_product()[cohort_index]
        } else {
            multiply_binary32(
                current.second_beta_product()[cohort_index],
                configuration.beta_two(),
            )
        });
    }
    Ok(UpdateCohortAgeState::from_persisted(
        next_first,
        next_second,
        current.update_count() + 1,
    ))
}

#[inline(never)]
fn multiply_binary32(left: f32, right: f32) -> f32 {
    left * right
}
