//! Runner-owned concrete step composition; the optimizer owns policy and adapter raw execution.

use crate::backend_adapter::{
    BurnOptimizerAllocation, BurnOptimizerContext, BurnOptimizerStepPort,
};
use crate::engine::{BurnGradientRegistry, BurnParameterRegistry, BurnResidentGradientSource};
use crate::optimizer::{
    OptimizerState, OptimizerStepCandidate, OptimizerStepError, apply_resident_step,
};
use kamerton_configuration::AdmittedConfiguration;

/// Complete private rust_burn parameter-and-state candidate retained on the ROCm device.
pub type BurnOptimizerStepCandidate = OptimizerStepCandidate<BurnOptimizerAllocation>;

pub(crate) type BurnOptimizerState = OptimizerState<BurnOptimizerAllocation>;

/// Applies one all-active resident rust_burn optimizer step without adopting its candidate.
///
/// The input registry exposes already-resident fp32 gradients; this boundary does not read their
/// payloads. Only scalar completion status and the update-count receipt are materialized.
///
/// # Errors
///
/// Returns a typed authority, inventory, numeric, allocation, runtime, or receipt refusal before
/// any private candidate becomes observable.
pub fn apply_step(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &BurnGradientRegistry,
    state: &OptimizerState<BurnOptimizerAllocation>,
) -> Result<BurnOptimizerStepCandidate, OptimizerStepError> {
    apply_step_resident(configuration, context, gradients, state)
}

pub(crate) fn apply_step_resident<GradientSource>(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &GradientSource,
    state: &OptimizerState<BurnOptimizerAllocation>,
) -> Result<BurnOptimizerStepCandidate, OptimizerStepError>
where
    GradientSource: BurnResidentGradientSource + ?Sized,
{
    let port = BurnOptimizerStepPort::new(context, gradients)?;
    apply_resident_step(configuration, context, gradients, state, &port, None)
}

pub(crate) fn into_adoptable_step(
    candidate: BurnOptimizerStepCandidate,
) -> Result<(BurnParameterRegistry, BurnOptimizerState, String), OptimizerStepError> {
    let generation = candidate.parameter_generation_id().to_owned();
    let (parameters, optimizer_state, batch_identity) = candidate.into_parts();
    let mut resident = Vec::new();
    resident
        .try_reserve_exact(parameters.len())
        .map_err(|_error| OptimizerStepError::AllocationFailed)?;
    for parameter in parameters {
        let (descriptor, allocation) = parameter.into_parts();
        resident.push((descriptor, allocation.into_parameter_tensor()?));
    }
    let registry = BurnParameterRegistry::from_resident(resident.into_boxed_slice(), generation)
        .map_err(|_error| OptimizerStepError::InventoryMismatch)?;
    Ok((registry, optimizer_state, batch_identity))
}

/// Applies an explicitly authenticated cohort freeze selection without adopting the candidate.
///
/// # Errors
/// Refuses mismatched authority, model, inventory or device results before publication.
pub fn apply_step_with_freeze(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &BurnGradientRegistry,
    state: &OptimizerState<BurnOptimizerAllocation>,
    freeze: &crate::optimizer::OptimizerFreezeSelection,
) -> Result<BurnOptimizerStepCandidate, OptimizerStepError> {
    apply_step_resident_with_freeze(configuration, context, gradients, state, freeze)
}

pub(crate) fn apply_step_resident_with_freeze<
    GradientSource: BurnResidentGradientSource + ?Sized,
>(
    configuration: &AdmittedConfiguration,
    context: &BurnOptimizerContext<'_>,
    gradients: &GradientSource,
    state: &OptimizerState<BurnOptimizerAllocation>,
    freeze: &crate::optimizer::OptimizerFreezeSelection,
) -> Result<BurnOptimizerStepCandidate, OptimizerStepError> {
    let port = BurnOptimizerStepPort::new(context, gradients)?;
    apply_resident_step(
        configuration,
        context,
        gradients,
        state,
        &port,
        Some(freeze),
    )
}
