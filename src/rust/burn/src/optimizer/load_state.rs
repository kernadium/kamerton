//! Authenticated construction of one complete resident optimizer-state load candidate.

use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_host_optimizer::resident::ResidentCohortAgeState;
use kamerton_tensorpack::TensorRecord;

use super::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentState,
    OptimizerParameterMomentState, OptimizerState, OptimizerStateAllocationAuthority,
    OptimizerStateLoadError, OptimizerStateLoadPort, OptimizerStateTensor, authenticate_state,
};

mod validation;
use validation::record_for_tensor;
pub(crate) use validation::{
    authenticate_optimizer_state_records, optimizer_state_tensorpack_budget,
};

type MomentPair<Allocation> = (
    OptimizerMomentState<Allocation>,
    OptimizerMomentState<Allocation>,
);

pub(crate) fn load_optimizer_state_candidate<Port>(
    configuration: &AdmittedConfiguration,
    current: &OptimizerState<Port::Allocation>,
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerState<Port::Allocation>, OptimizerStateLoadError>
where
    Port: OptimizerStateLoadPort + ?Sized,
{
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateLoadError::InventoryMismatch)?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let generation = current.parameter_generation_id();
    authenticate_state(
        &plan,
        configuration.model_configuration(),
        optimizer.optimizer_variant(),
        current,
        generation,
    )?;
    let initial_authority = port.authority()?;
    require_authority(configuration, generation, &initial_authority)?;
    let update_count = authenticate_optimizer_state_records(current, records)?;
    let parameter_states = upload_parameter_states(current, records, port)?;
    let cohort_ages = upload_cohort_ages(current, records, update_count, port)?;
    port.synchronize()?;
    if port.authority()? != initial_authority {
        return Err(OptimizerStateLoadError::AuthorityChanged);
    }
    Ok(OptimizerState::new(
        current.optimizer_variant(),
        parameter_states,
        cohort_ages,
        copy_text(generation)?,
    ))
}

fn require_authority(
    configuration: &AdmittedConfiguration,
    generation: &str,
    authority: &OptimizerStateAllocationAuthority,
) -> Result<(), OptimizerStateLoadError> {
    if authority.configuration_sha256() == configuration.configuration_sha256()
        && authority.parameter_generation_id() == generation
    {
        Ok(())
    } else {
        Err(OptimizerStateLoadError::AuthorityChanged)
    }
}

fn upload_parameter_states<Port: OptimizerStateLoadPort + ?Sized>(
    current: &OptimizerState<Port::Allocation>,
    records: &[TensorRecord],
    port: &Port,
) -> Result<Box<[OptimizerParameterMomentState<Port::Allocation>]>, OptimizerStateLoadError> {
    let mut states = Vec::new();
    states
        .try_reserve_exact(current.parameter_states().len())
        .map_err(|_error| OptimizerStateLoadError::AllocationFailed)?;
    for parameter in current.parameter_states() {
        let (first, second) = upload_moments(parameter, records, port)?;
        states.push(OptimizerParameterMomentState::new(
            parameter.parameter_descriptor().clone(),
            first,
            second,
        ));
    }
    Ok(states.into_boxed_slice())
}

fn upload_moments<Port: OptimizerStateLoadPort + ?Sized>(
    parameter: &OptimizerParameterMomentState<Port::Allocation>,
    records: &[TensorRecord],
    port: &Port,
) -> Result<MomentPair<Port::Allocation>, OptimizerStateLoadError> {
    Ok((
        upload_moment(parameter.first_moment(), records, port)?,
        upload_moment(parameter.second_moment(), records, port)?,
    ))
}

fn upload_moment<Port: OptimizerStateLoadPort + ?Sized>(
    current: &OptimizerMomentState<Port::Allocation>,
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerMomentState<Port::Allocation>, OptimizerStateLoadError> {
    match current {
        OptimizerMomentState::Binary32(tensor) => Ok(OptimizerMomentState::Binary32(
            upload_tensor(tensor, records, port)?,
        )),
        OptimizerMomentState::BlockwiseQ8(moment) => Ok(OptimizerMomentState::BlockwiseQ8(
            OptimizerBlockwiseQ8MomentState::new(
                moment.moment_kind(),
                upload_tensor(moment.moment_code(), records, port)?,
                upload_tensor(moment.moment_scale(), records, port)?,
            ),
        )),
    }
}

fn upload_cohort_ages<Port: OptimizerStateLoadPort + ?Sized>(
    current: &OptimizerState<Port::Allocation>,
    records: &[TensorRecord],
    update_count: u64,
    port: &Port,
) -> Result<OptimizerCohortAgeState<Port::Allocation>, OptimizerStateLoadError> {
    let ages = current.cohort_ages();
    Ok(OptimizerCohortAgeState::new(
        ResidentCohortAgeState::new(
            ages.cohort_count(),
            upload_tensor(ages.first_beta_product(), records, port)?,
            upload_tensor(ages.second_beta_product(), records, port)?,
            upload_tensor(ages.update_count(), records, port)?,
        ),
        update_count,
    ))
}

fn upload_tensor<Port: OptimizerStateLoadPort + ?Sized>(
    current: &OptimizerStateTensor<Port::Allocation>,
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerStateTensor<Port::Allocation>, OptimizerStateLoadError> {
    let descriptor = current.descriptor().clone();
    let record = record_for_tensor(current, records)?;
    let allocation = port.upload(&descriptor, record.payload())?;
    Ok(OptimizerStateTensor::new(descriptor, allocation))
}

fn copy_text(value: &str) -> Result<String, OptimizerStateLoadError> {
    let mut copied = String::new();
    copied
        .try_reserve_exact(value.len())
        .map_err(|_error| OptimizerStateLoadError::AllocationFailed)?;
    copied.push_str(value);
    Ok(copied)
}
