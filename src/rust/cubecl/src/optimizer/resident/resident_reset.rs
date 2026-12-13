//! Optimizer-owned complete reset decisions and state/publication assembly over raw ports.

use kamerton_configuration::{AdmittedConfiguration, ParameterShapeDescriptor};

use super::device_bindings::ResetAgeTensors;
use super::resident_codebooks::authenticated_codebooks;
use super::resident_device_port::ResidentOptimizerPort;
use super::resident_reset_parameters::transition_parameters;
use super::resident_storage::{allocate_state_tensor, require_inputs};
use super::{
    OptimizerCohortAgeState, OptimizerMomentState, OptimizerNeuronResetGenerationLedger,
    OptimizerParameterSource, OptimizerResetError, OptimizerResetMaterialProvider,
    OptimizerResetPublication, OptimizerResetRequest, OptimizerState, authenticate_reset,
};

pub(crate) struct ResidentResetInputs<'input, Port: ResidentOptimizerPort, Provider: ?Sized> {
    pub(crate) configuration: &'input AdmittedConfiguration,
    pub(crate) parameters: &'input dyn OptimizerParameterSource,
    pub(crate) parameter_buffers: &'input [&'input Port::Buffer],
    pub(crate) state: &'input OptimizerState<Port::Allocation>,
    pub(crate) ledger: &'input OptimizerNeuronResetGenerationLedger,
    pub(crate) request: OptimizerResetRequest<'input>,
    pub(crate) provider: &'input Provider,
    pub(crate) next_generation: &'input str,
}

pub(crate) struct ResidentResetCandidate<Port: ResidentOptimizerPort> {
    pub(crate) parameters: Vec<(ParameterShapeDescriptor, Port::Buffer)>,
    pub(crate) state: OptimizerState<Port::Allocation>,
    pub(crate) publication: OptimizerResetPublication,
}

pub(crate) fn execute_reset<Port, Provider>(
    port: &Port,
    inputs: ResidentResetInputs<'_, Port, Provider>,
) -> Result<ResidentResetCandidate<Port>, OptimizerResetError>
where
    Port: ResidentOptimizerPort,
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    let plan = authenticate_reset(
        inputs.configuration,
        inputs.parameters,
        inputs.state,
        inputs.ledger,
        inputs.request,
        inputs.provider,
    )?;
    require_inputs(
        port,
        plan.parameter_plan(),
        inputs.parameter_buffers,
        None,
        inputs.state,
    )?;
    let cohorts = kamerton_host_optimizer::reset::selected_cohorts(
        kamerton_host_optimizer::resident::cohort_count(
            inputs.configuration.model_configuration(),
        )?,
        plan.slices(),
    )?;
    let selected_cohorts = port.upload_unsigned8(&cohorts)?;
    let next_ages = transition_ages(port, inputs.state, &selected_cohorts)?;
    let codebooks = has_q8_state(inputs.state)
        .then(|| authenticated_codebooks(port))
        .transpose()?;
    let candidates = transition_parameters(
        port,
        inputs.parameter_buffers,
        inputs.state,
        &plan,
        &selected_cohorts,
        codebooks.as_ref(),
    )?;
    port.finish_reset()?;
    let optimizer = inputs
        .configuration
        .optimizer_configuration()
        .ok_or(super::OptimizerStateLoadError::MissingOptimizerConfiguration)?;
    let state = OptimizerState::new(
        optimizer.optimizer_variant(),
        candidates.states,
        next_ages,
        inputs.state.cohort_mappings().into(),
        inputs.next_generation.to_owned(),
    )
    .after_mutation(inputs.state);
    plan.validate_candidate(
        optimizer.optimizer_variant(),
        &state,
        inputs.next_generation,
    )?;
    let publication =
        plan.complete_evidence(optimizer.optimizer_variant(), inputs.next_generation)?;
    // This remains private. Runner materializes the required reset fingerprint before returning
    // an engine candidate; neither state, parameters nor publication can be adopted here.
    Ok(ResidentResetCandidate {
        parameters: candidates.entries,
        state,
        publication,
    })
}

fn transition_ages<Port: ResidentOptimizerPort>(
    port: &Port,
    state: &OptimizerState<Port::Allocation>,
    selected_cohorts: &Port::Buffer,
) -> Result<OptimizerCohortAgeState<Port::Allocation>, OptimizerResetError> {
    let current = state.cohort_ages();
    let next_first = allocate_state_tensor(port, current.first_beta_product().descriptor())?;
    let next_second = allocate_state_tensor(port, current.second_beta_product().descriptor())?;
    let next_count = allocate_state_tensor(port, current.update_count().descriptor())?;
    port.reset_ages(ResetAgeTensors {
        current_first: port.buffer(current.first_beta_product().allocation()),
        current_second: port.buffer(current.second_beta_product().allocation()),
        current_update_count: port.buffer(current.update_count().allocation()),
        selected_cohorts,
        next_first: port.buffer(next_first.allocation()),
        next_second: port.buffer(next_second.allocation()),
        next_update_count: port.buffer(next_count.allocation()),
    })?;
    Ok(OptimizerCohortAgeState::new(
        current.cohort_count(),
        next_first,
        next_second,
        next_count,
    ))
}

fn has_q8_state<Allocation>(state: &OptimizerState<Allocation>) -> bool {
    state
        .parameter_states()
        .iter()
        .any(|entry| matches!(entry.first_moment(), OptimizerMomentState::BlockwiseQ8(_)))
}
