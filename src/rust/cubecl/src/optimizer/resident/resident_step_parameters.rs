//! Optimizer-owned parameter, cohort, q8 and fresh-state decisions for a resident step.

use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_contracts::v1::ElementDataType;
use kamerton_host_optimizer::resident::uses_weight_decay;

use super::device_bindings::{
    BinaryMomentTensors, CodebookTensors, ParameterTensors, Q8MomentTensors,
};
use super::resident_device_port::ResidentOptimizerPort;
use super::resident_storage::allocate_state_tensor;
use super::transition_scalars::StepScalars;
use super::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentState,
    OptimizerParameterMomentState, OptimizerState, OptimizerStepError, OptimizerStepPlan,
};

pub(crate) struct ParameterCandidates<Port: ResidentOptimizerPort> {
    pub(crate) entries: Vec<(ParameterShapeDescriptor, Port::Buffer)>,
    pub(crate) states: Box<[OptimizerParameterMomentState<Port::Allocation>]>,
}

struct ParameterCandidate<Port: ResidentOptimizerPort> {
    entry: (ParameterShapeDescriptor, Port::Buffer),
    state: OptimizerParameterMomentState<Port::Allocation>,
}

pub(crate) struct StepTransitionContext<'input, Port: ResidentOptimizerPort> {
    pub(crate) port: &'input Port,
    pub(crate) parameters: &'input [&'input Port::Buffer],
    pub(crate) gradients: &'input [&'input Port::Buffer],
    pub(crate) current_state: &'input OptimizerState<Port::Allocation>,
    pub(crate) step_plan: &'input OptimizerStepPlan,
    pub(crate) active_cohorts: &'input Port::Buffer,
    pub(crate) next_ages: &'input OptimizerCohortAgeState<Port::Allocation>,
    pub(crate) codebooks: Option<&'input CodebookTensors<Port::Buffer>>,
    pub(crate) scalars: &'input StepScalars,
}

type MomentPair<Port> = (
    OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
    OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
);

pub(crate) fn transition_parameters<Port: ResidentOptimizerPort>(
    context: StepTransitionContext<'_, Port>,
) -> Result<ParameterCandidates<Port>, OptimizerStepError> {
    let capacity = usize::try_from(context.step_plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    let mut states = Vec::new();
    entries
        .try_reserve_exact(capacity)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    states
        .try_reserve_exact(capacity)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for parameter_index in 0..context.step_plan.parameter_count() {
        let index = usize::try_from(parameter_index)
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let descriptor = context.step_plan.descriptor(parameter_index)?;
        let cohort_mapping = context
            .current_state
            .cohort_mapping(index)
            .ok_or(OptimizerStepError::InventoryMismatch)?;
        let candidate = transition_parameter(
            &context,
            descriptor,
            context.parameters[index],
            context.gradients[index],
            &context.current_state.parameter_states()[index],
            cohort_mapping,
        )?;
        entries.push(candidate.entry);
        states.push(candidate.state);
    }
    Ok(ParameterCandidates {
        entries,
        states: states.into_boxed_slice(),
    })
}

fn transition_parameter<Port: ResidentOptimizerPort>(
    context: &StepTransitionContext<'_, Port>,
    descriptor: ParameterShapeDescriptor,
    parameter: &Port::Buffer,
    gradient: &Port::Buffer,
    current: &OptimizerParameterMomentState<Port::Allocation>,
    cohort_mapping: super::device_bindings::ParameterCohortMapping,
) -> Result<ParameterCandidate<Port>, OptimizerStepError> {
    let port = context.port;
    let next_parameter = port.allocate(descriptor.shape(), ElementDataType::Binary32)?;
    let common = ParameterTensors {
        parameter,
        gradient,
        cohort_mapping,
        active_cohorts: context.active_cohorts,
        next_first_products: port.buffer(context.next_ages.first_beta_product().allocation()),
        next_second_products: port.buffer(context.next_ages.second_beta_product().allocation()),
        next_parameter: &next_parameter,
    };
    let (first, second) = if let (Some(first), Some(second)) = (
        current.first_moment().binary32(),
        current.second_moment().binary32(),
    ) {
        let next_first = allocate_state_tensor(port, first.descriptor())?;
        let next_second = allocate_state_tensor(port, second.descriptor())?;
        port.apply_binary32(
            common,
            BinaryMomentTensors {
                current_first: port.buffer(first.allocation()),
                current_second: port.buffer(second.allocation()),
                next_first: port.buffer(next_first.allocation()),
                next_second: port.buffer(next_second.allocation()),
            },
            context.scalars,
            u32::from(uses_weight_decay(&descriptor)),
        )?;
        (
            OptimizerMomentState::Binary32(next_first),
            OptimizerMomentState::Binary32(next_second),
        )
    } else {
        transition_q8_parameter(
            port,
            &descriptor,
            common,
            current,
            context.codebooks,
            context.scalars,
        )?
    };
    Ok(ParameterCandidate {
        entry: (descriptor.clone(), next_parameter),
        state: OptimizerParameterMomentState::new(descriptor, first, second),
    })
}

fn transition_q8_parameter<Port: ResidentOptimizerPort>(
    port: &Port,
    descriptor: &ParameterShapeDescriptor,
    common: ParameterTensors<'_, Port::Buffer>,
    current: &OptimizerParameterMomentState<Port::Allocation>,
    codebooks: Option<&CodebookTensors<Port::Buffer>>,
    scalars: &StepScalars,
) -> Result<MomentPair<Port>, OptimizerStepError> {
    let first = current
        .first_moment()
        .blockwise_q8()
        .ok_or(OptimizerStepError::InventoryMismatch)?;
    let second = current
        .second_moment()
        .blockwise_q8()
        .ok_or(OptimizerStepError::InventoryMismatch)?;
    let next_first_code = allocate_state_tensor(port, first.moment_code().descriptor())?;
    let next_first_scale = allocate_state_tensor(port, first.moment_scale().descriptor())?;
    let next_second_code = allocate_state_tensor(port, second.moment_code().descriptor())?;
    let next_second_scale = allocate_state_tensor(port, second.moment_scale().descriptor())?;
    let decoded_first = port.allocate(descriptor.shape(), ElementDataType::Binary32)?;
    let decoded_second = port.allocate(descriptor.shape(), ElementDataType::Binary32)?;
    let next_first = port.allocate(descriptor.shape(), ElementDataType::Binary32)?;
    let next_second = port.allocate(descriptor.shape(), ElementDataType::Binary32)?;
    let changed_blocks = port.allocate(
        first.moment_scale().descriptor().shape(),
        ElementDataType::Unsigned8,
    )?;
    port.apply_q8(
        common,
        Q8MomentTensors {
            current_first_codes: port.buffer(first.moment_code().allocation()),
            current_first_scales: port.buffer(first.moment_scale().allocation()),
            current_second_codes: port.buffer(second.moment_code().allocation()),
            current_second_scales: port.buffer(second.moment_scale().allocation()),
            next_first_codes: port.buffer(next_first_code.allocation()),
            next_first_scales: port.buffer(next_first_scale.allocation()),
            next_second_codes: port.buffer(next_second_code.allocation()),
            next_second_scales: port.buffer(next_second_scale.allocation()),
            decoded_first: &decoded_first,
            decoded_second: &decoded_second,
            next_first: &next_first,
            next_second: &next_second,
            changed_blocks: &changed_blocks,
        },
        codebooks.ok_or(OptimizerStepError::Q8CodebookAuthenticationFailed)?,
        scalars,
        u32::from(uses_weight_decay(descriptor)),
    )?;
    Ok((
        OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
            first.moment_kind(),
            next_first_code,
            next_first_scale,
        )),
        OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
            second.moment_kind(),
            next_second_code,
            next_second_scale,
        )),
    ))
}
