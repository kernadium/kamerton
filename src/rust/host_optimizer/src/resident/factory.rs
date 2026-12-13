//! Shared preflight and fresh resident allocation logic for OPT-STATE-001 state construction.

use kamerton_configuration::{
    ConfigurationError, ModelConfiguration, OptimizerVariant, ParameterShapeDescriptor,
    ParameterShapePlan,
};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::{
    BlockwiseQ8MomentLayout, FIRST_BETA_PRODUCT, OptimizerBlockwiseQ8MomentState,
    OptimizerMomentState, OptimizerParameterMomentState, OptimizerStateInitialValue,
    OptimizerStateTensor, OptimizerStateTensorDescriptor, ResidentCohortAgeState,
    ResidentLayoutError, SECOND_BETA_PRODUCT, UPDATE_COUNT, cohort_count, joined_name,
    moment_suffix, scale_count, uses_blockwise_q8,
};

/// Preflights metadata capacity and byte extents before any resident allocation occurs.
///
/// # Errors
///
/// Refuses unrepresentable counts, parameter-plan errors, or host byte-extent overflow.
pub fn preflight_resident_state<Allocation, Error>(
    plan: &ParameterShapePlan,
    model: &ModelConfiguration,
    variant: OptimizerVariant,
) -> Result<(), Error>
where
    Error: From<ResidentLayoutError> + From<ConfigurationError>,
{
    let parameter_count = usize::try_from(plan.parameter_count())
        .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    let _ = parameter_count
        .checked_mul(size_of::<OptimizerParameterMomentState<Allocation>>())
        .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        require_parameter_extents(variant, &descriptor)?;
    }
    let cohort_shape = TensorShape::new(&[cohort_count(model)?])
        .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    Ok(require_byte_extent(&cohort_shape, size_of::<f32>())?)
}

/// Allocates zero-initialized first and second moments for every parameter in `plan`.
///
/// # Errors
///
/// Refuses unrepresentable counts, host metadata allocation failure, or port allocation refusal.
pub fn create_resident_parameter_states<Allocation, Error>(
    variant: OptimizerVariant,
    plan: &ParameterShapePlan,
    allocate: &mut impl FnMut(
        &OptimizerStateTensorDescriptor,
        OptimizerStateInitialValue,
    ) -> Result<Allocation, Error>,
) -> Result<Box<[OptimizerParameterMomentState<Allocation>]>, Error>
where
    Error: From<ResidentLayoutError> + From<ConfigurationError>,
{
    let capacity = usize::try_from(plan.parameter_count())
        .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    let mut states = Vec::new();
    states
        .try_reserve_exact(capacity)
        .map_err(|_error| ResidentLayoutError::AllocationFailed)?;
    for index in 0..plan.parameter_count() {
        let parameter = plan.descriptor(index)?;
        let first =
            create_resident_moment(variant, &parameter, BlockwiseQ8MomentKind::First, allocate)?;
        let second =
            create_resident_moment(variant, &parameter, BlockwiseQ8MomentKind::Second, allocate)?;
        states.push(OptimizerParameterMomentState::new(parameter, first, second));
    }
    Ok(states.into_boxed_slice())
}

/// Allocates fresh positive-one cohort beta-product vectors and a zero update-count scalar.
///
/// # Errors
///
/// Refuses unrepresentable cohort counts or port allocation failure.
pub fn create_resident_cohort_ages<Allocation, Error>(
    model: &ModelConfiguration,
    allocate: &mut impl FnMut(
        &OptimizerStateTensorDescriptor,
        OptimizerStateInitialValue,
    ) -> Result<Allocation, Error>,
) -> Result<ResidentCohortAgeState<Allocation>, Error>
where
    Error: From<ResidentLayoutError>,
{
    let count = cohort_count(model)?;
    let cohort_shape =
        TensorShape::new(&[count]).map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    let first = allocate_tensor(
        allocate,
        OptimizerStateTensorDescriptor::new(
            FIRST_BETA_PRODUCT.to_owned(),
            cohort_shape.clone(),
            ElementDataType::Binary32,
        ),
        OptimizerStateInitialValue::PositiveOneBinary32,
    )?;
    let second = allocate_tensor(
        allocate,
        OptimizerStateTensorDescriptor::new(
            SECOND_BETA_PRODUCT.to_owned(),
            cohort_shape,
            ElementDataType::Binary32,
        ),
        OptimizerStateInitialValue::PositiveOneBinary32,
    )?;
    let scalar_shape =
        TensorShape::new(&[]).map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    let update_count = allocate_tensor(
        allocate,
        OptimizerStateTensorDescriptor::new(
            UPDATE_COUNT.to_owned(),
            scalar_shape,
            ElementDataType::Unsigned64,
        ),
        OptimizerStateInitialValue::ZeroUnsigned64,
    )?;
    Ok(ResidentCohortAgeState::new(
        count,
        first,
        second,
        update_count,
    ))
}

fn require_parameter_extents(
    variant: OptimizerVariant,
    parameter: &ParameterShapeDescriptor,
) -> Result<(), ResidentLayoutError> {
    if uses_blockwise_q8(variant, parameter) {
        require_byte_extent(parameter.shape(), size_of::<u8>())?;
        let scale_shape = TensorShape::new(&[scale_count(parameter.shape().element_count())])
            .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
        return require_byte_extent(&scale_shape, size_of::<f32>());
    }
    require_byte_extent(parameter.shape(), size_of::<f32>())
}

fn require_byte_extent(
    shape: &TensorShape,
    element_size: usize,
) -> Result<(), ResidentLayoutError> {
    let element_count = usize::try_from(shape.element_count())
        .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
    let _ = element_count
        .checked_mul(element_size)
        .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
    Ok(())
}

fn create_resident_moment<Allocation, Error>(
    variant: OptimizerVariant,
    parameter: &ParameterShapeDescriptor,
    kind: BlockwiseQ8MomentKind,
    allocate: &mut impl FnMut(
        &OptimizerStateTensorDescriptor,
        OptimizerStateInitialValue,
    ) -> Result<Allocation, Error>,
) -> Result<OptimizerMomentState<Allocation>, Error>
where
    Error: From<ResidentLayoutError>,
{
    if uses_blockwise_q8(variant, parameter) {
        let layout = BlockwiseQ8MomentLayout::new(parameter, kind)?;
        let code_fill = match kind {
            BlockwiseQ8MomentKind::First => OptimizerStateInitialValue::FirstMomentPositiveZeroCode,
            BlockwiseQ8MomentKind::Second => OptimizerStateInitialValue::SecondMomentZeroCode,
        };
        let code = allocate_tensor(allocate, layout.moment_code().clone(), code_fill)?;
        let scale = allocate_tensor(
            allocate,
            layout.moment_scale().clone(),
            OptimizerStateInitialValue::PositiveZeroBinary32,
        )?;
        return Ok(OptimizerMomentState::BlockwiseQ8(
            OptimizerBlockwiseQ8MomentState::new(layout.moment_kind(), code, scale),
        ));
    }
    let descriptor = OptimizerStateTensorDescriptor::new(
        joined_name(parameter.canonical_name(), moment_suffix(kind))?,
        parameter.shape().clone(),
        ElementDataType::Binary32,
    );
    allocate_tensor(
        allocate,
        descriptor,
        OptimizerStateInitialValue::PositiveZeroBinary32,
    )
    .map(OptimizerMomentState::Binary32)
}

fn allocate_tensor<Allocation, Error>(
    allocate: &mut impl FnMut(
        &OptimizerStateTensorDescriptor,
        OptimizerStateInitialValue,
    ) -> Result<Allocation, Error>,
    descriptor: OptimizerStateTensorDescriptor,
    initial_value: OptimizerStateInitialValue,
) -> Result<OptimizerStateTensor<Allocation>, Error>
where
    Error: From<ResidentLayoutError>,
{
    if descriptor.data_type() != initial_value.data_type() {
        return Err(ResidentLayoutError::ParameterPlanMismatch.into());
    }
    let allocation = allocate(&descriptor, initial_value)?;
    Ok(OptimizerStateTensor::new(descriptor, allocation))
}
