//! Atomic construction of one complete fresh state candidate.

use crate::configuration::{OptimizerConfiguration, OptimizerVariant, ParameterShapePlan};

use super::allocation::{empty_vec, filled_vec, preflight};
use super::authentication::authenticate;
use super::cohort_layout::CohortLayout;
use super::q8_codebook::{SIGNED_ZERO_CODE, UNSIGNED_ZERO_CODE};
use super::resident::{scale_count, uses_blockwise_q8};
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerParameterMomentState,
    OptimizerParameterSource, OptimizerState, OptimizerStateError, UpdateCohortAgeState,
};

/// Authenticates one parameter generation and atomically constructs fresh OPT-STATE-001 state.
///
/// All target extents are preflighted before the parameter source is observed. The source is then
/// authenticated completely before any state payload is allocated. A refusal returns no partial
/// state candidate.
///
/// # Errors
///
/// Returns a typed configuration, source, authentication, extent, or allocation refusal.
pub fn create_state(
    optimizer_configuration: &OptimizerConfiguration,
    parameter_plan: &ParameterShapePlan,
    parameter_source: &dyn OptimizerParameterSource,
) -> Result<OptimizerState, OptimizerStateError> {
    let variant = optimizer_configuration.optimizer_variant();
    let cohort_layout = CohortLayout::derive(parameter_plan)?;
    preflight(variant, parameter_plan, cohort_layout.cohort_count)?;
    let generation_id = authenticate(parameter_plan, parameter_source)?;
    let entries = create_parameter_states(variant, parameter_plan)?;
    let cohort_ages = UpdateCohortAgeState::fresh(
        filled_vec(cohort_layout.cohort_count, 1.0_f32)?,
        filled_vec(cohort_layout.cohort_count, 1.0_f32)?,
    );
    Ok(OptimizerState::fresh(
        variant,
        entries,
        cohort_ages,
        generation_id,
    ))
}

fn create_parameter_states(
    variant: OptimizerVariant,
    plan: &ParameterShapePlan,
) -> Result<Vec<OptimizerParameterMomentState>, OptimizerStateError> {
    let mut entries = empty_vec(plan.parameter_count())?;
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let first = create_moment(variant, &descriptor, OptimizerMomentKind::First)?;
        let second = create_moment(variant, &descriptor, OptimizerMomentKind::Second)?;
        entries.push(OptimizerParameterMomentState::new(
            descriptor, first, second,
        ));
    }
    Ok(entries)
}

fn create_moment(
    variant: OptimizerVariant,
    descriptor: &crate::configuration::ParameterShapeDescriptor,
    moment_kind: OptimizerMomentKind,
) -> Result<OptimizerMomentStorage, OptimizerStateError> {
    let element_count = descriptor.shape().element_count();
    if uses_blockwise_q8(variant, descriptor) {
        let zero_code = match moment_kind {
            OptimizerMomentKind::First => SIGNED_ZERO_CODE,
            OptimizerMomentKind::Second => UNSIGNED_ZERO_CODE,
        };
        return Ok(OptimizerMomentStorage::blockwise_q8(
            moment_kind,
            filled_vec(element_count, zero_code)?,
            filled_vec(scale_count(element_count), 0.0_f32)?,
        ));
    }
    Ok(OptimizerMomentStorage::binary32(filled_vec(
        element_count,
        0.0_f32,
    )?))
}
