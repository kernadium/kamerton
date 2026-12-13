//! Atomic AdamW parameter-and-state candidate construction through consumer-owned ports.

use crate::configuration::{OptimizerConfiguration, ParameterShapePlan};

use super::age_transition::advance_ages;
use super::authentication::authenticate;
use super::cohort_layout::CohortLayout;
use super::gradient_source::authenticate_gradients;
use super::state_validation::validate_state;
use super::step_transition::apply_step_transition;
use super::{
    OptimizerParameterUpdateTransaction, OptimizerState, OptimizerStepCandidate,
    OptimizerStepError, OptimizerStepRequest,
};

/// Builds one complete optimizer-step candidate without adopting mutable engine state.
///
/// # Errors
///
/// Returns the first typed parameter, gradient, state, freeze, numeric, or transaction refusal.
pub fn apply_step(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    request: OptimizerStepRequest<'_>,
    mut parameter_transaction: Box<dyn OptimizerParameterUpdateTransaction>,
) -> Result<OptimizerStepCandidate, OptimizerStepError> {
    request
        .optimizer_state
        .require_mutation_compatibility(plan, configuration)?;
    let current_generation = authenticate(plan, request.parameter_source)?;
    let gradient_generation = authenticate_gradients(plan, request.gradient_source)?;
    require_generation(&current_generation, &gradient_generation)?;
    require_generation(
        &current_generation,
        parameter_transaction.source_parameter_generation_id(),
    )?;
    validate_state(
        plan,
        configuration.optimizer_variant(),
        &current_generation,
        request.optimizer_state,
    )?;
    request
        .freeze_selection
        .require_layout(CohortLayout::derive(plan)?)?;
    let next_ages = advance_ages(
        plan,
        configuration,
        request.optimizer_state.cohort_ages(),
        request.freeze_selection,
    )?;
    let entries = apply_step_transition(
        plan,
        configuration,
        &request,
        &next_ages,
        parameter_transaction.as_mut(),
    )?;
    require_generation(
        &current_generation,
        &request.parameter_source.parameter_generation_id()?,
    )?;
    require_generation(
        &gradient_generation,
        &request.gradient_source.source_parameter_generation_id()?,
    )?;
    let next_parameter_source = parameter_transaction.complete()?;
    let next_generation = authenticate(plan, next_parameter_source.as_ref())?;
    // PROTOCOL-001: even a byte-identical all-frozen update is a new transaction generation.
    if next_generation == current_generation {
        return Err(OptimizerStepError::ParameterGenerationMismatch);
    }
    let next_state = OptimizerState::fresh(
        configuration.optimizer_variant(),
        entries,
        next_ages,
        next_generation.clone(),
    )
    .after_mutation(request.optimizer_state);
    validate_state(
        plan,
        configuration.optimizer_variant(),
        &next_generation,
        &next_state,
    )?;
    require_generation(
        &next_generation,
        &next_parameter_source.parameter_generation_id()?,
    )?;
    Ok(OptimizerStepCandidate {
        parameter_source: next_parameter_source,
        optimizer_state: next_state,
    })
}

fn require_generation(expected: &str, observed: &str) -> Result<(), OptimizerStepError> {
    if expected != observed {
        return Err(OptimizerStepError::ParameterGenerationMismatch);
    }
    Ok(())
}
