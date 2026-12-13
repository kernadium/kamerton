//! Shared structural validation of resident OPT-STATE-001 state and age inventories.

use kamerton_configuration::{
    ConfigurationError, OptimizerVariant, ParameterShapeDescriptor, ParameterShapePlan,
};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::{
    BlockwiseQ8MomentLayout, FIRST_BETA_PRODUCT, OptimizerMomentState,
    OptimizerParameterMomentState, OptimizerStateTensor, ResidentCohortAgeState,
    ResidentLayoutError, SECOND_BETA_PRODUCT, UPDATE_COUNT, joined_name, moment_suffix,
    uses_blockwise_q8,
};

/// Refusal reported when live resident state disagrees with configuration or moment layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidentStateValidationError {
    /// Configuration parameter plan lookup failed.
    Configuration(ConfigurationError),
    /// Parameter, moment, descriptor, or cohort-age inventory mismatches the active plan.
    InventoryMismatch,
    /// A checked count or shape extent is not representable.
    ExtentUnrepresentable,
    /// Underlying resident layout formatting or descriptor creation failed.
    Layout(ResidentLayoutError),
}

impl From<ConfigurationError> for ResidentStateValidationError {
    fn from(value: ConfigurationError) -> Self {
        Self::Configuration(value)
    }
}

impl From<ResidentLayoutError> for ResidentStateValidationError {
    fn from(value: ResidentLayoutError) -> Self {
        Self::Layout(value)
    }
}

/// Validates parameter moments, representations, descriptors, and cohort ages against `plan`.
///
/// # Errors
///
/// Refuses variant/count/descriptor mismatches, unrepresentable counts, or age-tensor mismatches.
pub fn validate_resident_state<Allocation>(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    expected_cohort_count: u64,
    observed_variant: OptimizerVariant,
    parameter_states: &[OptimizerParameterMomentState<Allocation>],
    ages: &ResidentCohortAgeState<Allocation>,
) -> Result<(), ResidentStateValidationError> {
    let expected_count = usize::try_from(plan.parameter_count())
        .map_err(|_error| ResidentStateValidationError::ExtentUnrepresentable)?;
    if observed_variant != variant || parameter_states.len() != expected_count {
        return Err(ResidentStateValidationError::InventoryMismatch);
    }
    for index in 0..plan.parameter_count() {
        let expected = plan.descriptor(index)?;
        let observed = parameter_states
            .get(
                usize::try_from(index)
                    .map_err(|_error| ResidentStateValidationError::ExtentUnrepresentable)?,
            )
            .ok_or(ResidentStateValidationError::InventoryMismatch)?;
        if observed.parameter_descriptor() != &expected {
            return Err(ResidentStateValidationError::InventoryMismatch);
        }
        validate_moment(
            variant,
            &expected,
            BlockwiseQ8MomentKind::First,
            observed.first_moment(),
        )?;
        validate_moment(
            variant,
            &expected,
            BlockwiseQ8MomentKind::Second,
            observed.second_moment(),
        )?;
    }
    validate_ages(expected_cohort_count, ages)
}

fn validate_moment<Allocation>(
    variant: OptimizerVariant,
    parameter: &ParameterShapeDescriptor,
    kind: BlockwiseQ8MomentKind,
    moment: &OptimizerMomentState<Allocation>,
) -> Result<(), ResidentStateValidationError> {
    if uses_blockwise_q8(variant, parameter) {
        let expected = BlockwiseQ8MomentLayout::new(parameter, kind)?;
        let observed = moment
            .blockwise_q8()
            .ok_or(ResidentStateValidationError::InventoryMismatch)?;
        if observed.moment_kind() != kind
            || observed.moment_code().descriptor() != expected.moment_code()
            || observed.moment_scale().descriptor() != expected.moment_scale()
        {
            return Err(ResidentStateValidationError::InventoryMismatch);
        }
        return Ok(());
    }
    let observed = moment
        .binary32()
        .ok_or(ResidentStateValidationError::InventoryMismatch)?;
    let name = joined_name(parameter.canonical_name(), moment_suffix(kind))?;
    require_tensor(
        observed,
        &name,
        parameter.shape(),
        ElementDataType::Binary32,
    )
}

fn validate_ages<Allocation>(
    expected_cohort_count: u64,
    ages: &ResidentCohortAgeState<Allocation>,
) -> Result<(), ResidentStateValidationError> {
    if ages.cohort_count() != expected_cohort_count {
        return Err(ResidentStateValidationError::InventoryMismatch);
    }
    let vector = TensorShape::new(&[expected_cohort_count])
        .map_err(|_error| ResidentStateValidationError::ExtentUnrepresentable)?;
    require_tensor(
        ages.first_beta_product(),
        FIRST_BETA_PRODUCT,
        &vector,
        ElementDataType::Binary32,
    )?;
    require_tensor(
        ages.second_beta_product(),
        SECOND_BETA_PRODUCT,
        &vector,
        ElementDataType::Binary32,
    )?;
    let scalar = TensorShape::new(&[])
        .map_err(|_error| ResidentStateValidationError::ExtentUnrepresentable)?;
    require_tensor(
        ages.update_count(),
        UPDATE_COUNT,
        &scalar,
        ElementDataType::Unsigned64,
    )
}

fn require_tensor<Allocation>(
    tensor: &OptimizerStateTensor<Allocation>,
    name: &str,
    shape: &TensorShape,
    data_type: ElementDataType,
) -> Result<(), ResidentStateValidationError> {
    let observed = tensor.descriptor();
    if observed.canonical_name() == name
        && observed.shape() == shape
        && observed.data_type() == data_type
    {
        Ok(())
    } else {
        Err(ResidentStateValidationError::InventoryMismatch)
    }
}
