//! Optimizer-owned material, moment-layout and fresh-state decisions for resident reset.

use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_contracts::v1::ElementDataType;

use super::device_bindings::{
    CodebookTensors, ResetBinaryMomentTensors, ResetParameterTensors, ResetQ8MomentTensors,
};
use super::resident_device_port::ResidentOptimizerPort;
use super::resident_storage::allocate_state_tensor;
use super::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerParameterMomentState,
    OptimizerResetError, OptimizerResetPlan, OptimizerState,
};

type ResetMomentPair<Port> = (
    OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
    OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
);

pub(crate) struct ResetParameterCandidates<Port: ResidentOptimizerPort> {
    pub(crate) entries: Vec<(ParameterShapeDescriptor, Port::Buffer)>,
    pub(crate) states:
        Box<[OptimizerParameterMomentState<<Port as ResidentOptimizerPort>::Allocation>]>,
}

struct ParameterCandidate<Port: ResidentOptimizerPort> {
    entry: (ParameterShapeDescriptor, Port::Buffer),
    state: OptimizerParameterMomentState<<Port as ResidentOptimizerPort>::Allocation>,
}

struct ResetParameterInput<'a, Port: ResidentOptimizerPort> {
    descriptor: &'a ParameterShapeDescriptor,
    current_parameter: &'a Port::Buffer,
    current_state: &'a OptimizerParameterMomentState<<Port as ResidentOptimizerPort>::Allocation>,
    cohort_mapping: super::device_bindings::ParameterCohortMapping,
}

pub(crate) fn transition_parameters<Port: ResidentOptimizerPort>(
    port: &Port,
    parameters: &[&Port::Buffer],
    current_state: &OptimizerState<Port::Allocation>,
    plan: &OptimizerResetPlan,
    selected_cohorts: &Port::Buffer,
    codebooks: Option<&CodebookTensors<Port::Buffer>>,
) -> Result<ResetParameterCandidates<Port>, OptimizerResetError> {
    let count = usize::try_from(plan.parameter_plan().parameter_count())
        .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    let mut states = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| OptimizerResetError::AllocationFailed)?;
    states
        .try_reserve_exact(count)
        .map_err(|_| OptimizerResetError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_plan().parameter_count() {
        let index = usize::try_from(parameter_index)
            .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?;
        let descriptor = plan.parameter_plan().descriptor(parameter_index)?;
        let cohort_mapping = current_state
            .cohort_mapping(index)
            .ok_or_else(inventory_mismatch)?;
        let candidate = transition_parameter(
            port,
            ResetParameterInput {
                descriptor: &descriptor,
                current_parameter: parameters[index],
                current_state: &current_state.parameter_states()[index],
                cohort_mapping,
            },
            plan,
            selected_cohorts,
            codebooks,
        )?;
        entries.push(candidate.entry);
        states.push(candidate.state);
    }
    Ok(ResetParameterCandidates {
        entries,
        states: states.into_boxed_slice(),
    })
}

fn transition_parameter<Port: ResidentOptimizerPort>(
    port: &Port,
    input: ResetParameterInput<'_, Port>,
    plan: &OptimizerResetPlan,
    selected_cohorts: &Port::Buffer,
    codebooks: Option<&CodebookTensors<Port::Buffer>>,
) -> Result<ParameterCandidate<Port>, OptimizerResetError> {
    let material =
        kamerton_host_optimizer::reset::parameter_material(input.descriptor, plan.slices())?;
    let replacement_mask = port.upload_unsigned8(&material.mask)?;
    let replacement_values = port.upload_binary32(&material.values)?;
    let next_parameter = port.allocate(input.descriptor.shape(), ElementDataType::Binary32)?;
    let parameter = ResetParameterTensors {
        current_parameter: input.current_parameter,
        replacement_mask: &replacement_mask,
        replacement_values: &replacement_values,
        next_parameter: &next_parameter,
    };
    let (first, second) = if let (Some(first), Some(second)) = (
        input.current_state.first_moment().binary32(),
        input.current_state.second_moment().binary32(),
    ) {
        transition_binary32(port, parameter, first, second)?
    } else {
        transition_q8(
            port,
            input.descriptor,
            parameter,
            input.current_state,
            input.cohort_mapping,
            selected_cohorts,
            codebooks.ok_or({
                OptimizerResetError::Transition(
                    crate::optimizer::OptimizerStepError::Q8CodebookAuthenticationFailed,
                )
            })?,
        )?
    };
    Ok(ParameterCandidate {
        entry: (input.descriptor.clone(), next_parameter),
        state: OptimizerParameterMomentState::new(input.descriptor.clone(), first, second),
    })
}

fn transition_binary32<Port: ResidentOptimizerPort>(
    port: &Port,
    parameter: ResetParameterTensors<'_, Port::Buffer>,
    current_first: &crate::optimizer::OptimizerStateTensor<
        <Port as ResidentOptimizerPort>::Allocation,
    >,
    current_second: &crate::optimizer::OptimizerStateTensor<
        <Port as ResidentOptimizerPort>::Allocation,
    >,
) -> Result<ResetMomentPair<Port>, OptimizerResetError> {
    let next_first = allocate_state_tensor(port, current_first.descriptor())?;
    let next_second = allocate_state_tensor(port, current_second.descriptor())?;
    port.reset_binary32(
        parameter,
        ResetBinaryMomentTensors {
            current_first: port.buffer(current_first.allocation()),
            current_second: port.buffer(current_second.allocation()),
            next_first: port.buffer(next_first.allocation()),
            next_second: port.buffer(next_second.allocation()),
        },
    )?;
    Ok((
        OptimizerMomentState::Binary32(next_first),
        OptimizerMomentState::Binary32(next_second),
    ))
}

fn transition_q8<Port: ResidentOptimizerPort>(
    port: &Port,
    descriptor: &ParameterShapeDescriptor,
    parameter: ResetParameterTensors<'_, Port::Buffer>,
    current: &OptimizerParameterMomentState<<Port as ResidentOptimizerPort>::Allocation>,
    cohort_mapping: super::device_bindings::ParameterCohortMapping,
    selected_cohorts: &Port::Buffer,
    codebooks: &CodebookTensors<Port::Buffer>,
) -> Result<ResetMomentPair<Port>, OptimizerResetError> {
    let first = current
        .first_moment()
        .blockwise_q8()
        .ok_or_else(inventory_mismatch)?;
    let second = current
        .second_moment()
        .blockwise_q8()
        .ok_or_else(inventory_mismatch)?;
    let allocations = Q8ResetAllocations::new(port, descriptor, first, second)?;
    port.reset_q8(
        parameter,
        allocations.tensors(port, first, second, cohort_mapping, selected_cohorts),
        codebooks,
    )?;
    Ok(allocations.into_moments(first.moment_kind(), second.moment_kind()))
}

struct Q8ResetAllocations<Port: ResidentOptimizerPort> {
    first_code: crate::optimizer::OptimizerStateTensor<<Port as ResidentOptimizerPort>::Allocation>,
    first_scale:
        crate::optimizer::OptimizerStateTensor<<Port as ResidentOptimizerPort>::Allocation>,
    second_code:
        crate::optimizer::OptimizerStateTensor<<Port as ResidentOptimizerPort>::Allocation>,
    second_scale:
        crate::optimizer::OptimizerStateTensor<<Port as ResidentOptimizerPort>::Allocation>,
    decoded_first: Port::Buffer,
    decoded_second: Port::Buffer,
    next_first: Port::Buffer,
    next_second: Port::Buffer,
    changed_blocks: Port::Buffer,
}

impl<Port: ResidentOptimizerPort> Q8ResetAllocations<Port> {
    fn new(
        port: &Port,
        descriptor: &ParameterShapeDescriptor,
        first: &OptimizerBlockwiseQ8MomentState<<Port as ResidentOptimizerPort>::Allocation>,
        second: &OptimizerBlockwiseQ8MomentState<<Port as ResidentOptimizerPort>::Allocation>,
    ) -> Result<Self, OptimizerResetError> {
        Ok(Self {
            first_code: allocate_state_tensor(port, first.moment_code().descriptor())?,
            first_scale: allocate_state_tensor(port, first.moment_scale().descriptor())?,
            second_code: allocate_state_tensor(port, second.moment_code().descriptor())?,
            second_scale: allocate_state_tensor(port, second.moment_scale().descriptor())?,
            decoded_first: port.allocate(descriptor.shape(), ElementDataType::Binary32)?,
            decoded_second: port.allocate(descriptor.shape(), ElementDataType::Binary32)?,
            next_first: port.allocate(descriptor.shape(), ElementDataType::Binary32)?,
            next_second: port.allocate(descriptor.shape(), ElementDataType::Binary32)?,
            changed_blocks: port.allocate(
                first.moment_scale().descriptor().shape(),
                ElementDataType::Unsigned8,
            )?,
        })
    }

    fn tensors<'tensor>(
        &'tensor self,
        port: &Port,
        first: &'tensor OptimizerBlockwiseQ8MomentState<
            <Port as ResidentOptimizerPort>::Allocation,
        >,
        second: &'tensor OptimizerBlockwiseQ8MomentState<
            <Port as ResidentOptimizerPort>::Allocation,
        >,
        cohort_mapping: super::device_bindings::ParameterCohortMapping,
        selected_cohorts: &'tensor Port::Buffer,
    ) -> ResetQ8MomentTensors<'tensor, Port::Buffer> {
        ResetQ8MomentTensors {
            current_first_codes: port.buffer(first.moment_code().allocation()),
            current_first_scales: port.buffer(first.moment_scale().allocation()),
            current_second_codes: port.buffer(second.moment_code().allocation()),
            current_second_scales: port.buffer(second.moment_scale().allocation()),
            cohort_mapping,
            selected_cohorts,
            decoded_first: &self.decoded_first,
            decoded_second: &self.decoded_second,
            next_first: &self.next_first,
            next_second: &self.next_second,
            changed_blocks: &self.changed_blocks,
            next_first_codes: port.buffer(self.first_code.allocation()),
            next_first_scales: port.buffer(self.first_scale.allocation()),
            next_second_codes: port.buffer(self.second_code.allocation()),
            next_second_scales: port.buffer(self.second_scale.allocation()),
        }
    }

    fn into_moments(
        self,
        first_kind: crate::optimizer::OptimizerMomentKind,
        second_kind: crate::optimizer::OptimizerMomentKind,
    ) -> (
        OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
        OptimizerMomentState<<Port as ResidentOptimizerPort>::Allocation>,
    ) {
        (
            OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
                first_kind,
                self.first_code,
                self.first_scale,
            )),
            OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
                second_kind,
                self.second_code,
                self.second_scale,
            )),
        )
    }
}

fn inventory_mismatch() -> OptimizerResetError {
    OptimizerResetError::Transition(crate::optimizer::OptimizerStepError::InventoryMismatch)
}
