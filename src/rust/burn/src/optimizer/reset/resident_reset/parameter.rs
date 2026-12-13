//! Reset representation selection and state wrapping owned by the host optimizer.

use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::super::reset_device_port::{
    OptimizerResetDevicePort, ResetBinaryRequest, ResetQ8Request,
};
use super::super::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerParameterMomentState,
    OptimizerResetError, OptimizerResetPlan, OptimizerState, OptimizerStateTensor,
    OptimizerStepError,
};

pub(super) struct ResetParameterCandidates<Port: OptimizerResetDevicePort> {
    pub(super) parameters: Box<[(ParameterShapeDescriptor, Port::Parameter)]>,
    pub(super) states: Box<[OptimizerParameterMomentState<Port::Allocation>]>,
    pub(super) statuses: Vec<Port::Status>,
}

struct ParameterCandidate<Port: OptimizerResetDevicePort> {
    parameter: (ParameterShapeDescriptor, Port::Parameter),
    state: OptimizerParameterMomentState<Port::Allocation>,
    status: Port::Status,
}

pub(super) fn transition_parameters<Port: OptimizerResetDevicePort>(
    port: &Port,
    current_state: &OptimizerState<Port::Allocation>,
    plan: &OptimizerResetPlan,
    codebooks: Option<&Port::Codebooks>,
) -> Result<ResetParameterCandidates<Port>, OptimizerResetError> {
    let capacity = usize::try_from(plan.parameter_plan().parameter_count())
        .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?;
    let mut parameters = Vec::new();
    let mut states = Vec::new();
    let mut statuses = Vec::new();
    parameters
        .try_reserve_exact(capacity)
        .map_err(|_error| OptimizerResetError::AllocationFailed)?;
    states
        .try_reserve_exact(capacity)
        .map_err(|_error| OptimizerResetError::AllocationFailed)?;
    statuses
        .try_reserve_exact(capacity)
        .map_err(|_error| OptimizerResetError::AllocationFailed)?;
    for index in 0..capacity {
        let descriptor = plan.parameter_plan().descriptor(
            u64::try_from(index).map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?,
        )?;
        port.require_parameter(index)?;
        let current = current_state
            .parameter_states()
            .get(index)
            .ok_or_else(inventory_mismatch)?;
        let material = port.upload_material(
            descriptor.shape().dimensions(),
            kamerton_host_optimizer::reset::parameter_material(&descriptor, plan.slices())?,
        )?;
        let candidate =
            transition_parameter(port, index, &descriptor, current, material, codebooks)?;
        parameters.push(candidate.parameter);
        states.push(candidate.state);
        statuses.push(candidate.status);
    }
    Ok(ResetParameterCandidates {
        parameters: parameters.into_boxed_slice(),
        states: states.into_boxed_slice(),
        statuses,
    })
}

fn transition_parameter<Port: OptimizerResetDevicePort>(
    port: &Port,
    index: usize,
    descriptor: &ParameterShapeDescriptor,
    current: &OptimizerParameterMomentState<Port::Allocation>,
    material: Port::Material,
    codebooks: Option<&Port::Codebooks>,
) -> Result<ParameterCandidate<Port>, OptimizerResetError> {
    match (current.first_moment(), current.second_moment()) {
        (OptimizerMomentState::Binary32(first), OptimizerMomentState::Binary32(second)) => {
            let observed = port.reset_binary32(
                ResetBinaryRequest {
                    parameter_index: index,
                    first: first.allocation(),
                    second: second.allocation(),
                },
                material,
            )?;
            Ok(ParameterCandidate {
                parameter: (descriptor.clone(), observed.parameter),
                state: OptimizerParameterMomentState::new(
                    descriptor.clone(),
                    OptimizerMomentState::Binary32(OptimizerStateTensor::new(
                        first.descriptor().clone(),
                        observed.first,
                    )),
                    OptimizerMomentState::Binary32(OptimizerStateTensor::new(
                        second.descriptor().clone(),
                        observed.second,
                    )),
                ),
                status: observed.status,
            })
        }
        (OptimizerMomentState::BlockwiseQ8(first), OptimizerMomentState::BlockwiseQ8(second)) => {
            let observed = port.reset_q8(
                ResetQ8Request {
                    parameter_index: index,
                    first_code: first.moment_code().allocation(),
                    first_scale: first.moment_scale().allocation(),
                    second_code: second.moment_code().allocation(),
                    second_scale: second.moment_scale().allocation(),
                },
                material,
                codebooks.ok_or_else(inventory_mismatch)?,
            )?;
            Ok(ParameterCandidate {
                parameter: (descriptor.clone(), observed.parameter),
                state: OptimizerParameterMomentState::new(
                    descriptor.clone(),
                    OptimizerMomentState::BlockwiseQ8(q8_state(
                        first,
                        BlockwiseQ8MomentKind::First,
                        observed.first_code,
                        observed.first_scale,
                    )),
                    OptimizerMomentState::BlockwiseQ8(q8_state(
                        second,
                        BlockwiseQ8MomentKind::Second,
                        observed.second_code,
                        observed.second_scale,
                    )),
                ),
                status: observed.status,
            })
        }
        _ => Err(inventory_mismatch()),
    }
}

fn q8_state<Allocation>(
    current: &OptimizerBlockwiseQ8MomentState<Allocation>,
    kind: BlockwiseQ8MomentKind,
    code: Allocation,
    scale: Allocation,
) -> OptimizerBlockwiseQ8MomentState<Allocation> {
    OptimizerBlockwiseQ8MomentState::new(
        kind,
        OptimizerStateTensor::new(current.moment_code().descriptor().clone(), code),
        OptimizerStateTensor::new(current.moment_scale().descriptor().clone(), scale),
    )
}

fn inventory_mismatch() -> OptimizerResetError {
    OptimizerResetError::Transition(OptimizerStepError::InventoryMismatch)
}
