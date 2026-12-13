//! Atomic construction of one complete fresh optimizer-state candidate.

use kamerton_configuration::{ModelConfiguration, OptimizerConfiguration, ParameterShapePlan};
use kamerton_host_optimizer::resident::{
    create_resident_cohort_ages, create_resident_parameter_states, preflight_resident_state,
};

use super::authentication::authenticate;
use super::{
    OptimizerParameterSource, OptimizerState, OptimizerStateAllocationPort, OptimizerStateError,
};

/// Authenticates one parameter generation and constructs fresh optimizer-owned state.
///
/// The optimizer core depends only on backend-neutral configuration, parameter-source, and
/// allocation interfaces. The rust_cubecl adapter implements both full-width and typed blockwise-q8 state.
///
/// # Errors
///
/// Returns a typed plan, source, extent, allocation, or synchronization refusal without returning
/// partial state.
pub fn create_state<Source, Port>(
    optimizer_configuration: &OptimizerConfiguration,
    model_configuration: &ModelConfiguration,
    parameter_source: &Source,
    allocation_port: &Port,
) -> Result<OptimizerState<Port::Allocation>, OptimizerStateError>
where
    Source: OptimizerParameterSource,
    Port: OptimizerStateAllocationPort,
{
    let plan = ParameterShapePlan::new(model_configuration);
    let variant = optimizer_configuration.optimizer_variant();
    preflight_resident_state::<Port::Allocation, OptimizerStateError>(
        &plan,
        model_configuration,
        variant,
    )?;
    let cohort_mappings =
        super::device_bindings::ParameterCohortMapping::for_model(&plan, model_configuration)?;
    let generation_id = authenticate(&plan, parameter_source)?;
    let mut allocate = |descriptor: &_, initial_value: _| {
        allocation_port
            .allocate(descriptor, initial_value)
            .map_err(OptimizerStateError::from)
    };
    let parameter_states = create_resident_parameter_states(variant, &plan, &mut allocate)?;
    let cohort_ages = create_resident_cohort_ages(model_configuration, &mut allocate)?;
    allocation_port.synchronize()?;
    Ok(OptimizerState::new(
        variant,
        parameter_states,
        cohort_ages,
        cohort_mappings,
        generation_id,
    ))
}
