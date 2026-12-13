//! Complete optimizer-owned resident step over concrete typed device operations.

use kamerton_configuration::{
    ModelConfiguration, OptimizerConfiguration, ParameterShapeDescriptor, ParameterShapePlan,
};

use super::device_bindings::AgeTensors;
use super::resident_codebooks::authenticated_codebooks;
use super::resident_device_port::ResidentOptimizerPort;
use super::resident_step_parameters::{StepTransitionContext, transition_parameters};
use super::resident_storage::{allocate_state_tensor, require_inputs};
use super::transition_scalars::StepScalars;
use super::{
    OptimizerCohortAgeState, OptimizerFreezeSelection, OptimizerGradientSource,
    OptimizerParameterSource, OptimizerState, OptimizerStepError, authenticate_step,
};

pub(crate) struct ResidentStepInputs<'input, Port: ResidentOptimizerPort> {
    pub(crate) model: &'input ModelConfiguration,
    pub(crate) optimizer: &'input OptimizerConfiguration,
    pub(crate) parameters: &'input dyn OptimizerParameterSource,
    pub(crate) gradients: &'input dyn OptimizerGradientSource,
    pub(crate) state: &'input OptimizerState<Port::Allocation>,
    pub(crate) parameter_buffers: &'input [&'input Port::Buffer],
    pub(crate) gradient_buffers: &'input [&'input Port::Buffer],
    pub(crate) freeze: &'input OptimizerFreezeSelection,
    pub(crate) next_generation: &'input str,
}

pub(crate) struct ResidentCandidate<Port: ResidentOptimizerPort> {
    pub(crate) parameters: Vec<(ParameterShapeDescriptor, Port::Buffer)>,
    pub(crate) state: OptimizerState<Port::Allocation>,
}

pub(crate) fn execute_step<Port: ResidentOptimizerPort>(
    port: &Port,
    inputs: ResidentStepInputs<'_, Port>,
) -> Result<ResidentCandidate<Port>, OptimizerStepError> {
    if inputs.next_generation == inputs.parameters.parameter_generation_id()? {
        return Err(OptimizerStepError::ParameterGenerationMismatch);
    }
    let step_plan = authenticate_step(
        inputs.model,
        inputs.optimizer,
        inputs.parameters,
        inputs.gradients,
        inputs.state,
        inputs.freeze,
    )?;
    require_inputs(
        port,
        &ParameterShapePlan::new(inputs.model),
        inputs.parameter_buffers,
        Some(inputs.gradient_buffers),
        inputs.state,
    )?;
    let active_cohorts = port.upload_unsigned8(&step_plan.active_cohorts(inputs.freeze)?)?;
    let scalars = StepScalars::new(inputs.optimizer);
    let next_ages = transition_ages(port, inputs.state, &active_cohorts, &scalars)?;
    let codebooks = inputs
        .state
        .parameter_states()
        .iter()
        .any(|entry| entry.first_moment().blockwise_q8().is_some())
        .then(|| authenticated_codebooks(port))
        .transpose()?;
    let candidates = transition_parameters(StepTransitionContext {
        port,
        parameters: inputs.parameter_buffers,
        gradients: inputs.gradient_buffers,
        current_state: inputs.state,
        step_plan: &step_plan,
        active_cohorts: &active_cohorts,
        next_ages: &next_ages,
        codebooks: codebooks.as_ref(),
        scalars: &scalars,
    })?;
    // Flush and read every enqueued phase status in one device sync before state assembly.
    port.finish_step()?;
    let next_update_count = inputs
        .state
        .update_count_value()
        .checked_add(1)
        .ok_or(OptimizerStepError::UpdateCountExhausted)?;
    // The runner receives a whole candidate; no source allocation or state owner is mutated.
    let state = OptimizerState::new(
        inputs.optimizer.optimizer_variant(),
        candidates.states,
        next_ages,
        inputs.state.cohort_mappings().into(),
        inputs.next_generation.to_owned(),
    )
    .after_mutation(inputs.state)
    .with_update_count(next_update_count);
    Ok(ResidentCandidate {
        parameters: candidates.entries,
        state,
    })
}

fn transition_ages<Port: ResidentOptimizerPort>(
    port: &Port,
    state: &OptimizerState<Port::Allocation>,
    active_cohorts: &Port::Buffer,
    scalars: &StepScalars,
) -> Result<OptimizerCohortAgeState<Port::Allocation>, OptimizerStepError> {
    let current = state.cohort_ages();
    let next_first = allocate_state_tensor(port, current.first_beta_product().descriptor())?;
    let next_second = allocate_state_tensor(port, current.second_beta_product().descriptor())?;
    let next_count = allocate_state_tensor(port, current.update_count().descriptor())?;
    port.advance_ages(
        AgeTensors {
            current_first: port.buffer(current.first_beta_product().allocation()),
            current_second: port.buffer(current.second_beta_product().allocation()),
            current_update_count: port.buffer(current.update_count().allocation()),
            active_cohorts,
            next_first: port.buffer(next_first.allocation()),
            next_second: port.buffer(next_second.allocation()),
            next_update_count: port.buffer(next_count.allocation()),
        },
        scalars,
    )?;
    Ok(OptimizerCohortAgeState::new(
        current.cohort_count(),
        next_first,
        next_second,
        next_count,
    ))
}
