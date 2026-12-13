//! Optimizer-owned state inventory checks and fresh-state assembly over raw buffer ports.

use kamerton_configuration::ParameterShapePlan;
use kamerton_contracts::v1::ElementDataType;

use super::resident_device_port::ResidentOptimizerPort;
use super::{
    OptimizerMomentState, OptimizerState, OptimizerStateTensor, OptimizerStateTensorDescriptor,
    OptimizerStepError,
};

pub(crate) fn require_inputs<Port: ResidentOptimizerPort>(
    port: &Port,
    plan: &ParameterShapePlan,
    parameters: &[&Port::Buffer],
    gradients: Option<&[&Port::Buffer]>,
    state: &OptimizerState<Port::Allocation>,
) -> Result<(), OptimizerStepError> {
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    if parameters.len() != count || gradients.is_some_and(|values| values.len() != count) {
        return Err(OptimizerStepError::InventoryMismatch);
    }
    for index in 0..count {
        let descriptor = plan.descriptor(index as u64)?;
        port.require_buffer(
            parameters[index],
            descriptor.shape(),
            ElementDataType::Binary32,
        )?;
        if let Some(gradients) = gradients {
            port.require_buffer(
                gradients[index],
                descriptor.shape(),
                ElementDataType::Binary32,
            )?;
        }
        let moments = &state.parameter_states()[index];
        require_moment(port, moments.first_moment())?;
        require_moment(port, moments.second_moment())?;
    }
    let ages = state.cohort_ages();
    require_tensor(port, ages.first_beta_product())?;
    require_tensor(port, ages.second_beta_product())?;
    require_tensor(port, ages.update_count())
}

fn require_moment<Port: ResidentOptimizerPort>(
    port: &Port,
    moment: &OptimizerMomentState<Port::Allocation>,
) -> Result<(), OptimizerStepError> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => require_tensor(port, tensor),
        OptimizerMomentState::BlockwiseQ8(q8) => {
            require_tensor(port, q8.moment_code())?;
            require_tensor(port, q8.moment_scale())
        }
    }
}

fn require_tensor<Port: ResidentOptimizerPort>(
    port: &Port,
    tensor: &OptimizerStateTensor<Port::Allocation>,
) -> Result<(), OptimizerStepError> {
    port.require_buffer(
        port.buffer(tensor.allocation()),
        tensor.descriptor().shape(),
        tensor.descriptor().data_type(),
    )
}

pub(crate) fn allocate_state_tensor<Port: ResidentOptimizerPort>(
    port: &Port,
    descriptor: &OptimizerStateTensorDescriptor,
) -> Result<OptimizerStateTensor<Port::Allocation>, OptimizerStepError> {
    let buffer = port.allocate(descriptor.shape(), descriptor.data_type())?;
    Ok(OptimizerStateTensor::new(
        descriptor.clone(),
        port.own_buffer(buffer),
    ))
}
