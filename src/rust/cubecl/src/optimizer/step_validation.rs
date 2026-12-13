//! Complete structural authentication before any resident optimizer-step launch.

use kamerton_configuration::{
    ModelConfiguration, OptimizerConfiguration, OptimizerVariant, ParameterShapeDescriptor,
    ParameterShapePlan,
};
use kamerton_host_optimizer::resident::{ResidentStateValidationError, validate_resident_state};

use super::authentication::authenticate;
use super::{
    CohortLayout, OptimizerFreezeSelection, OptimizerGradientSource, OptimizerParameterSource,
    OptimizerState, OptimizerStepError,
};

/// Authenticated plan and cohort mapping retained for one private apply transaction.
pub(crate) struct OptimizerStepPlan {
    plan: ParameterShapePlan,
    layout: CohortLayout,
}

impl OptimizerStepPlan {
    pub(crate) fn parameter_count(&self) -> u64 {
        self.plan.parameter_count()
    }

    pub(crate) fn descriptor(
        &self,
        index: u64,
    ) -> Result<ParameterShapeDescriptor, OptimizerStepError> {
        Ok(self.plan.descriptor(index)?)
    }

    pub(crate) fn active_cohorts(
        &self,
        freeze: &OptimizerFreezeSelection,
    ) -> Result<Vec<u8>, OptimizerStepError> {
        let count = usize::try_from(self.layout.cohort_count())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let mut active = Vec::new();
        active
            .try_reserve_exact(count)
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        for cohort in 0..self.layout.cohort_count() {
            active.push(u8::from(!freeze.selection.is_frozen(cohort)?));
        }
        Ok(active)
    }
}

/// Authenticates parameters, gradients, optimizer state, and freeze authority before execution.
pub(crate) fn authenticate_step<Allocation>(
    model: &ModelConfiguration,
    optimizer: &OptimizerConfiguration,
    parameters: &dyn OptimizerParameterSource,
    gradients: &dyn OptimizerGradientSource,
    state: &OptimizerState<Allocation>,
    freeze: &OptimizerFreezeSelection,
) -> Result<OptimizerStepPlan, OptimizerStepError> {
    if let Some(field) = state.first_mutation_mismatch(model, optimizer)? {
        return Err(OptimizerStepError::CompatibilityMismatch(field));
    }
    let plan = ParameterShapePlan::new(model);
    let layout = CohortLayout::derive_from_model(model)?;
    if freeze.layout != layout {
        return Err(OptimizerStepError::InvalidFreezeSelection);
    }
    let parameter_generation = authenticate(&plan, parameters)?;
    let gradient_generation = authenticate_gradients(&plan, gradients)?;
    if parameter_generation != gradient_generation
        || state.parameter_generation_id() != parameter_generation
    {
        return Err(OptimizerStepError::ParameterGenerationMismatch);
    }
    validate_state_layout(&plan, layout, optimizer.optimizer_variant(), state)?;
    Ok(OptimizerStepPlan { plan, layout })
}

fn authenticate_gradients(
    plan: &ParameterShapePlan,
    gradients: &dyn OptimizerGradientSource,
) -> Result<String, OptimizerStepError> {
    let count = gradients.gradient_count()?;
    if count != plan.parameter_count() {
        return Err(OptimizerStepError::InventoryMismatch);
    }
    let generation = gradients.source_parameter_generation_id()?;
    for index in 0..count {
        let expected = plan.descriptor(index)?;
        let observed = gradients.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStepError::InventoryMismatch);
        }
    }
    if gradients.gradient_count()? != count
        || gradients.source_parameter_generation_id()? != generation
    {
        return Err(OptimizerStepError::InventoryMismatch);
    }
    Ok(generation)
}

pub(crate) fn validate_state_layout<Allocation>(
    plan: &ParameterShapePlan,
    layout: CohortLayout,
    variant: OptimizerVariant,
    state: &OptimizerState<Allocation>,
) -> Result<(), OptimizerStepError> {
    validate_resident_state(
        plan,
        variant,
        layout.cohort_count(),
        state.optimizer_variant(),
        state.parameter_states(),
        state.cohort_ages(),
    )
    .map_err(|error| match error {
        ResidentStateValidationError::Configuration(inner) => {
            OptimizerStepError::Configuration(inner)
        }
        ResidentStateValidationError::InventoryMismatch => OptimizerStepError::InventoryMismatch,
        ResidentStateValidationError::ExtentUnrepresentable => {
            OptimizerStepError::ExtentUnrepresentable
        }
        ResidentStateValidationError::Layout(inner) => inner.into(),
    })
}
