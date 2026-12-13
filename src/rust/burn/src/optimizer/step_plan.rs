//! Backend-neutral rust_burn optimizer-step authentication, cohort mapping, and generation authority.

use super::{
    OptimizerCohortSlice, OptimizerGradientSource, OptimizerParameterSource, OptimizerState,
    OptimizerStateAllocationAuthority, OptimizerStepError, cohort_slice,
};
use kamerton_configuration::{
    AdmittedConfiguration, ModelConfiguration, OptimizerConfiguration, OptimizerVariant,
    ParameterShapeDescriptor, ParameterShapePlan,
};
use kamerton_contracts::v1::is_valid_execution_identifier;
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_host_optimizer::resident::{
    ResidentLayoutError, ResidentStateValidationError, cohort_count, validate_resident_state,
};

mod generation;
use generation::derive_generation;

#[cfg(test)]
mod when_freeze_authority_is_bound_tests;

/// Materialized fp32 scalar record supplied to the fixed device program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OptimizerStepScalars {
    learning_rate: f32,
    beta_one: f32,
    beta_two: f32,
    epsilon: f32,
    weight_decay: f32,
}

impl OptimizerStepScalars {
    pub(crate) const fn new(configuration: &OptimizerConfiguration) -> Self {
        Self {
            learning_rate: configuration.learning_rate(),
            beta_one: configuration.beta_one(),
            beta_two: configuration.beta_two(),
            epsilon: configuration.optimizer_epsilon(),
            weight_decay: configuration.weight_decay(),
        }
    }

    pub(crate) const fn learning_rate(self) -> f32 {
        self.learning_rate
    }

    pub(crate) const fn beta_one(self) -> f32 {
        self.beta_one
    }

    pub(crate) const fn beta_two(self) -> f32 {
        self.beta_two
    }

    pub(crate) const fn epsilon(self) -> f32 {
        self.epsilon
    }

    pub(crate) const fn weight_decay(self) -> f32 {
        self.weight_decay
    }
}

/// Complete authenticated host plan for one private selected-cohort device transition.
pub(crate) struct OptimizerStepPlan {
    parameter_plan: ParameterShapePlan,
    model: ModelConfiguration,
    optimizer_variant: OptimizerVariant,
    scalars: OptimizerStepScalars,
    configuration_sha256: String,
    source_parameter_generation_id: String,
    next_update_count: u64,
    next_parameter_generation_id: String,
    batch_identity: String,
    freeze: Option<super::OptimizerFreezeSelection>,
    active_mask: Option<Vec<u8>>,
}

impl OptimizerStepPlan {
    pub(crate) fn freeze(&self) -> Option<&super::OptimizerFreezeSelection> {
        self.freeze.as_ref()
    }
    pub(crate) fn active_mask(&self) -> Option<&[u8]> {
        self.active_mask.as_deref()
    }
    pub(crate) fn parameter_count(&self) -> u64 {
        self.parameter_plan.parameter_count()
    }

    pub(crate) fn descriptor(
        &self,
        index: u64,
    ) -> Result<ParameterShapeDescriptor, OptimizerStepError> {
        self.parameter_plan.descriptor(index).map_err(Into::into)
    }

    pub(crate) const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    pub(crate) const fn scalars(&self) -> OptimizerStepScalars {
        self.scalars
    }

    pub(crate) const fn next_update_count(&self) -> u64 {
        self.next_update_count
    }

    pub(crate) fn next_parameter_generation_id(&self) -> &str {
        &self.next_parameter_generation_id
    }

    pub(crate) fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    pub(crate) fn into_candidate_authority(self) -> (String, String, String, String) {
        (
            self.configuration_sha256,
            self.source_parameter_generation_id,
            self.next_parameter_generation_id,
            self.batch_identity,
        )
    }

    pub(crate) fn cohort_slice(
        &self,
        descriptor: &ParameterShapeDescriptor,
    ) -> Result<OptimizerCohortSlice, OptimizerStepError> {
        cohort_slice(&self.model, descriptor)
    }
}

/// Authenticates one apply request without observing a device payload.
///
/// The caller-provided native `batch_identity` is an input-plus-target content authority. A
/// future protocol adapter must derive it from those authenticated artifact identities. The
/// resulting generation formula is rust_burn-local; it is not a cross-engine identifier algorithm.
/// Explicit freeze requests bind the authenticated artifact digest and complete ordinal set.
/// The retained internal all-active entry has no request artifact and preserves its prior identity.
pub(crate) fn authenticate_step<Allocation>(
    configuration: &AdmittedConfiguration,
    parameters: &(impl OptimizerParameterSource + ?Sized),
    gradients: &(impl OptimizerGradientSource + ?Sized),
    state: &OptimizerState<Allocation>,
    allocation_authority: &OptimizerStateAllocationAuthority,
    freeze: Option<&super::OptimizerFreezeSelection>,
) -> Result<OptimizerStepPlan, OptimizerStepError> {
    if let Some(freeze) = freeze {
        freeze.require_model(configuration.model_configuration())?;
    }
    let _authenticated_bytes = configuration.serialize()?;
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStepError::MissingOptimizerConfiguration)?;
    let parameter_plan = ParameterShapePlan::new(configuration.model_configuration());
    let parameter_generation = authenticate_parameters(&parameter_plan, parameters)?;
    authenticate_gradients(
        &parameter_plan,
        gradients,
        configuration.configuration_sha256(),
        &parameter_generation,
    )?;
    authenticate_state(
        &parameter_plan,
        configuration.model_configuration(),
        optimizer.optimizer_variant(),
        state,
        &parameter_generation,
    )?;
    authenticate_adapter(
        configuration.configuration_sha256(),
        &parameter_generation,
        allocation_authority,
    )?;
    let next_update_count = state
        .cohort_ages()
        .update_count_value()
        .checked_add(1)
        .ok_or(OptimizerStepError::UpdateCountExhausted)?;
    let next_parameter_generation_id = derive_generation(
        configuration.configuration_sha256(),
        &parameter_generation,
        gradients,
        state.parameter_generation_id(),
        next_update_count,
        freeze,
    )?;
    Ok(OptimizerStepPlan {
        parameter_plan,
        model: *configuration.model_configuration(),
        optimizer_variant: optimizer.optimizer_variant(),
        scalars: OptimizerStepScalars::new(optimizer),
        configuration_sha256: copy_text(configuration.configuration_sha256())?,
        source_parameter_generation_id: parameter_generation,
        next_update_count,
        next_parameter_generation_id,
        batch_identity: copy_text(gradients.batch_identity())?,
        active_mask: freeze
            .map(super::OptimizerFreezeSelection::active_mask)
            .transpose()?,
        freeze: freeze.cloned(),
    })
}

fn authenticate_parameters(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerParameterSource + ?Sized),
) -> Result<String, OptimizerStepError> {
    let count = source.parameter_count()?;
    let generation = source.parameter_generation_id()?;
    if count != plan.parameter_count() || !is_lowercase_sha256_hex(&generation) {
        return Err(OptimizerStepError::InventoryMismatch);
    }
    for index in 0..count {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStepError::InventoryMismatch);
        }
    }
    if source.parameter_count()? != count || source.parameter_generation_id()? != generation {
        return Err(OptimizerStepError::AuthorityMismatch);
    }
    Ok(generation)
}

fn authenticate_gradients(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerGradientSource + ?Sized),
    configuration_sha256: &str,
    parameter_generation: &str,
) -> Result<(), OptimizerStepError> {
    if !is_lowercase_sha256_hex(source.configuration_sha256())
        || !is_lowercase_sha256_hex(source.source_parameter_generation_id())
        || !is_valid_execution_identifier(source.batch_identity())
        || source.configuration_sha256() != configuration_sha256
        || source.source_parameter_generation_id() != parameter_generation
        || source.gradient_count() != plan.parameter_count()
    {
        return Err(OptimizerStepError::AuthorityMismatch);
    }
    for index in 0..plan.parameter_count() {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStepError::InventoryMismatch);
        }
    }
    Ok(())
}

fn authenticate_adapter(
    configuration_sha256: &str,
    parameter_generation: &str,
    authority: &OptimizerStateAllocationAuthority,
) -> Result<(), OptimizerStepError> {
    if !is_lowercase_sha256_hex(configuration_sha256)
        || !is_lowercase_sha256_hex(authority.configuration_sha256())
        || !is_lowercase_sha256_hex(authority.parameter_generation_id())
    {
        return Err(OptimizerStepError::InvalidAuthorityIdentity);
    }
    if authority.configuration_sha256() != configuration_sha256
        || authority.parameter_generation_id() != parameter_generation
    {
        return Err(OptimizerStepError::AuthorityMismatch);
    }
    Ok(())
}

pub(crate) fn authenticate_state<Allocation>(
    plan: &ParameterShapePlan,
    model: &ModelConfiguration,
    variant: OptimizerVariant,
    state: &OptimizerState<Allocation>,
    parameter_generation: &str,
) -> Result<(), OptimizerStepError> {
    if state.parameter_generation_id() != parameter_generation {
        return Err(OptimizerStepError::InventoryMismatch);
    }
    let count = cohort_count(model).map_err(|_error| OptimizerStepError::InventoryMismatch)?;
    validate_resident_state(
        plan,
        variant,
        count,
        state.optimizer_variant(),
        state.parameter_states(),
        &state.cohort_ages().tensors,
    )
    .map_err(|error| match error {
        ResidentStateValidationError::Configuration(inner) => {
            OptimizerStepError::Configuration(inner)
        }
        ResidentStateValidationError::Layout(ResidentLayoutError::AllocationFailed) => {
            OptimizerStepError::AllocationFailed
        }
        ResidentStateValidationError::InventoryMismatch
        | ResidentStateValidationError::Layout(_) => OptimizerStepError::InventoryMismatch,
        ResidentStateValidationError::ExtentUnrepresentable => {
            OptimizerStepError::ExtentUnrepresentable
        }
    })
}

fn copy_text(value: &str) -> Result<String, OptimizerStepError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| OptimizerStepError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
