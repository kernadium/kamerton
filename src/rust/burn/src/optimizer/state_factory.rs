//! Atomic construction of one complete fresh rust_burn optimizer-state candidate.

use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_host_optimizer::resident::{
    create_resident_cohort_ages, create_resident_parameter_states, preflight_resident_state,
};

use super::{
    OptimizerCohortAgeState, OptimizerParameterSource, OptimizerState,
    OptimizerStateAllocationAuthority, OptimizerStateAllocationPort, OptimizerStateError,
};

/// Authenticates one complete parameter generation and constructs fresh resident state.
///
/// Exact configuration bytes, configuration SHA-256, parameter count/order/names/shapes, source
/// generation, and adapter authority are checked before allocation. Source and adapter authority
/// are checked again after one terminal synchronization. A refusal returns no partial state.
///
/// # Errors
///
/// Returns a typed configuration, source, authority, extent, allocation, or synchronization
/// refusal.
pub fn create_state<Source, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    allocation_port: &Port,
) -> Result<OptimizerState<Port::Allocation>, OptimizerStateError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerStateAllocationPort + ?Sized,
{
    let _authenticated_bytes = configuration.serialize()?;
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateError::MissingOptimizerConfiguration)?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    preflight_resident_state::<Port::Allocation, OptimizerStateError>(
        &plan,
        configuration.model_configuration(),
        optimizer.optimizer_variant(),
    )?;
    let initial_source_generation = authenticate_source(&plan, parameter_source)?;
    let initial_authority = allocation_port.authority()?;
    authenticate_initial_authority(
        configuration,
        &initial_source_generation,
        &initial_authority,
    )?;
    let mut allocate = |descriptor: &_, initial_value: _| {
        allocation_port
            .allocate(descriptor, initial_value)
            .map_err(OptimizerStateError::from)
    };
    let parameter_states =
        create_resident_parameter_states(optimizer.optimizer_variant(), &plan, &mut allocate)?;
    let cohort_ages = OptimizerCohortAgeState::new(
        create_resident_cohort_ages(configuration.model_configuration(), &mut allocate)?,
        0,
    );
    allocation_port.synchronize()?;
    let final_source_generation = authenticate_source(&plan, parameter_source)?;
    let final_authority = allocation_port.authority()?;
    if final_source_generation != initial_source_generation || final_authority != initial_authority
    {
        return Err(OptimizerStateError::AuthorityChanged);
    }
    Ok(OptimizerState::new(
        optimizer.optimizer_variant(),
        parameter_states,
        cohort_ages,
        initial_source_generation,
    ))
}

fn authenticate_initial_authority(
    configuration: &AdmittedConfiguration,
    source_generation: &str,
    authority: &OptimizerStateAllocationAuthority,
) -> Result<(), OptimizerStateError> {
    if !is_lowercase_sha256_hex(configuration.configuration_sha256())
        || !is_lowercase_sha256_hex(source_generation)
        || !is_lowercase_sha256_hex(authority.configuration_sha256())
        || !is_lowercase_sha256_hex(authority.parameter_generation_id())
    {
        return Err(OptimizerStateError::InvalidAuthorityIdentity);
    }
    if authority.configuration_sha256() != configuration.configuration_sha256()
        || authority.parameter_generation_id() != source_generation
    {
        return Err(OptimizerStateError::AllocationAuthorityMismatch);
    }
    Ok(())
}

fn authenticate_source(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerParameterSource + ?Sized),
) -> Result<String, OptimizerStateError> {
    let count = source.parameter_count()?;
    let generation = source.parameter_generation_id()?;
    if count != plan.parameter_count() {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    if !is_lowercase_sha256_hex(&generation) {
        return Err(OptimizerStateError::InvalidAuthorityIdentity);
    }
    for index in 0..plan.parameter_count() {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStateError::ParameterPlanMismatch);
        }
    }
    if source.parameter_count()? != count || source.parameter_generation_id()? != generation {
        return Err(OptimizerStateError::AuthorityChanged);
    }
    Ok(generation)
}
