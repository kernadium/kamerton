//! Complete private candidate update/keep over the existing raw adapter port.

use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::TransitionStorage;
use crate::optimizer::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerParameterMomentState,
    OptimizerState, OptimizerStateTensor, OptimizerStateTensorDescriptor, OptimizerStepDevicePort,
    OptimizerStepError,
};

pub(super) enum TransitionMoments<Allocation> {
    Binary32 {
        first_descriptor: OptimizerStateTensorDescriptor,
        first_allocation: Allocation,
        second_descriptor: OptimizerStateTensorDescriptor,
        second_allocation: Allocation,
    },
    BlockwiseQ8 {
        first_code_descriptor: OptimizerStateTensorDescriptor,
        first_code: Allocation,
        first_scale_descriptor: OptimizerStateTensorDescriptor,
        first_scale: Allocation,
        second_code_descriptor: OptimizerStateTensorDescriptor,
        second_code: Allocation,
        second_scale_descriptor: OptimizerStateTensorDescriptor,
        second_scale: Allocation,
    },
}

impl<Allocation> TransitionMoments<Allocation> {
    pub(super) fn into_parameter_state(
        self,
        descriptor: ParameterShapeDescriptor,
    ) -> OptimizerParameterMomentState<Allocation> {
        let (first, second) = match self {
            Self::Binary32 {
                first_descriptor,
                first_allocation,
                second_descriptor,
                second_allocation,
            } => (
                OptimizerMomentState::Binary32(OptimizerStateTensor::new(
                    first_descriptor,
                    first_allocation,
                )),
                OptimizerMomentState::Binary32(OptimizerStateTensor::new(
                    second_descriptor,
                    second_allocation,
                )),
            ),
            Self::BlockwiseQ8 {
                first_code_descriptor,
                first_code,
                first_scale_descriptor,
                first_scale,
                second_code_descriptor,
                second_code,
                second_scale_descriptor,
                second_scale,
            } => (
                OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
                    BlockwiseQ8MomentKind::First,
                    OptimizerStateTensor::new(first_code_descriptor, first_code),
                    OptimizerStateTensor::new(first_scale_descriptor, first_scale),
                )),
                OptimizerMomentState::BlockwiseQ8(OptimizerBlockwiseQ8MomentState::new(
                    BlockwiseQ8MomentKind::Second,
                    OptimizerStateTensor::new(second_code_descriptor, second_code),
                    OptimizerStateTensor::new(second_scale_descriptor, second_scale),
                )),
            ),
        };
        OptimizerParameterMomentState::new(descriptor, first, second)
    }

    fn gate(
        &mut self,
        current: &OptimizerParameterMomentState<Allocation>,
        mut gate: impl FnMut(&mut Allocation, &Allocation) -> Result<(), OptimizerStepError>,
    ) -> Result<(), OptimizerStepError> {
        match (self, current.first_moment(), current.second_moment()) {
            (
                Self::Binary32 {
                    first_allocation,
                    second_allocation,
                    ..
                },
                OptimizerMomentState::Binary32(old_first),
                OptimizerMomentState::Binary32(old_second),
            ) => {
                gate(first_allocation, old_first.allocation())?;
                gate(second_allocation, old_second.allocation())
            }
            (
                Self::BlockwiseQ8 {
                    first_code,
                    first_scale,
                    second_code,
                    second_scale,
                    ..
                },
                OptimizerMomentState::BlockwiseQ8(old_first),
                OptimizerMomentState::BlockwiseQ8(old_second),
            ) => {
                gate(first_code, old_first.moment_code().allocation())?;
                gate(first_scale, old_first.moment_scale().allocation())?;
                gate(second_code, old_second.moment_code().allocation())?;
                gate(second_scale, old_second.moment_scale().allocation())
            }
            _ => Err(OptimizerStepError::InventoryMismatch),
        }
    }
}

pub(super) fn gate_candidates<Port: OptimizerStepDevicePort>(
    port: &Port,
    state: &OptimizerState<Port::Allocation>,
    storage: &mut TransitionStorage<Port::Allocation, Port::Status>,
    ages: &mut (Port::Allocation, Port::Allocation, Port::Allocation),
) -> Result<Port::Status, OptimizerStepError> {
    let status = port.aggregate_status(&storage.statuses);
    // All parameter-gradient and produced-state flags dominate every final device write.
    // No host branch decides update/keep; the existing completion boundary only refuses
    // publication of a failed private candidate.
    for (index, (parameter, mut moment)) in storage
        .parameters
        .iter_mut()
        .zip(storage.moments.drain(..))
        .enumerate()
    {
        port.gate_parameter(index, &mut parameter.allocation, &status)?;
        moment.gate(&state.parameter_states()[index], |next, current| {
            port.gate_state(next, current, &status)
        })?;
        storage
            .states
            .push(moment.into_parameter_state(parameter.descriptor().clone()));
    }
    let current_ages = state.cohort_ages();
    port.gate_state(
        &mut ages.0,
        current_ages.first_beta_product().allocation(),
        &status,
    )?;
    port.gate_state(
        &mut ages.1,
        current_ages.second_beta_product().allocation(),
        &status,
    )?;
    port.gate_state(
        &mut ages.2,
        current_ages.update_count().allocation(),
        &status,
    )?;

    Ok(status)
}
