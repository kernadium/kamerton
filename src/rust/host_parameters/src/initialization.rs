//! Complete row-major matrix generation and atomic constant adoption.

use crate::configuration::{
    GraphParameterRole, ModelConfiguration, ParameterKind, ParameterShapeDescriptor,
    ParameterShapePlan,
};
use crate::random_number_generation::{
    NormalMath, StrictNormalMath, indexed_normal, inverse_square_root, multiply_positive_normal,
};

use super::{ParameterInitializationError, ParameterRegistry, ParameterRegistryEntry};

/// Admits strict production math and materializes a complete internal parameter generation.
///
/// Matrices consume canonical random matrix ordinals, values consume row-major element indices,
/// normalization scales are exact one, and the optional output bias is exact positive zero. The
/// admitted provider identity is authenticated before any parameter candidate is materialized.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, or finite-value refusal without returning
/// a partial registry.
pub fn initialize_parameters(
    model: &ModelConfiguration,
    parameter_seed: u64,
) -> Result<ParameterRegistry, ParameterInitializationError> {
    let mut normal_math = StrictNormalMath::admit()?;
    validate_normal_math_identity(&normal_math)?;
    Ok(ParameterRegistry::new(
        materialize_parameter_entries_with_math(model, parameter_seed, &mut normal_math)?,
    ))
}

/// Verifies that an admitted normal-math provider reports the canonical strict identity.
///
/// # Errors
///
/// Returns [`ParameterInitializationError::Random`] when the provider identity disagrees.
pub fn validate_normal_math_identity<Math: NormalMath + ?Sized>(
    normal_math: &Math,
) -> Result<(), ParameterInitializationError> {
    if normal_math.identity() != StrictNormalMath::IDENTITY {
        return Err(ParameterInitializationError::Random(
            crate::random_number_generation::RandomInputError::StrictNormalMathProviderIdentityMismatch,
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn initialize_parameters_with_admitted_math<Math: NormalMath + ?Sized>(
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<ParameterRegistry, ParameterInitializationError> {
    validate_normal_math_identity(normal_math)?;
    initialize_parameters_with_math(model, parameter_seed, normal_math)
}

#[cfg(test)]
fn initialize_parameters_with_math<Math: NormalMath + ?Sized>(
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<ParameterRegistry, ParameterInitializationError> {
    Ok(ParameterRegistry::new(
        materialize_parameter_entries_with_math(model, parameter_seed, normal_math)?,
    ))
}

/// Materializes complete checked host parameter entries in canonical GRAPH-001 order.
///
/// The caller authenticates `normal_math` when strict production semantics are required.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, or finite-value refusal with no partial
/// entries returned.
pub fn materialize_parameter_entries_with_math<Math: NormalMath + ?Sized>(
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<Vec<ParameterRegistryEntry>, ParameterInitializationError> {
    let plan = ParameterShapePlan::new(model);
    let capacity = usize::try_from(plan.parameter_count())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(capacity)
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let values = match descriptor.kind() {
            ParameterKind::MatrixWeight => {
                generate_matrix(model, parameter_seed, &plan, &descriptor, normal_math)?
            }
            ParameterKind::NormalizationScale => filled_values(&descriptor, 1.0)?,
            ParameterKind::Bias => filled_values(&descriptor, 0.0)?,
        };
        entries.push(ParameterRegistryEntry::new(descriptor, values)?);
    }
    Ok(entries)
}

fn generate_matrix<Math: NormalMath + ?Sized>(
    model: &ModelConfiguration,
    parameter_seed: u64,
    plan: &ParameterShapePlan,
    descriptor: &ParameterShapeDescriptor,
    normal_math: &mut Math,
) -> Result<Vec<f32>, ParameterInitializationError> {
    let matrix_ordinal = plan.matrix_ordinal(descriptor)?;
    if plan.matrix_descriptor(matrix_ordinal)? != *descriptor {
        return Err(ParameterInitializationError::PlanMismatch);
    }
    let scale = effective_scale(model, descriptor.graph_role())?;
    let length = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    for element_index in 0..descriptor.shape().element_count() {
        let normal = indexed_normal(parameter_seed, matrix_ordinal, element_index, normal_math)?;
        let value = multiply32(normal, scale);
        if !value.is_finite() {
            return Err(ParameterInitializationError::NonFiniteValue);
        }
        values.push(value);
    }
    Ok(values)
}

/// Derives the frozen initialization scale for one matrix role.
///
/// # Errors
/// Refuses a non-matrix role or a frozen scalar-math failure.
pub fn effective_scale(
    model: &ModelConfiguration,
    role: GraphParameterRole,
) -> Result<f32, ParameterInitializationError> {
    match role {
        GraphParameterRole::InputProjectionWeight => Ok(inverse_square_root(model.input_width())?),
        GraphParameterRole::BlockUpProjectionWeight
        | GraphParameterRole::BlockGateProjectionWeight
        | GraphParameterRole::OutputProjectionWeight => {
            Ok(inverse_square_root(model.model_width())?)
        }
        GraphParameterRole::BlockDownProjectionWeight => Ok(multiply_positive_normal(
            inverse_square_root(model.intermediate_width())?,
            inverse_square_root(model.block_count())?,
        )?),
        GraphParameterRole::BlockNormalizationScale
        | GraphParameterRole::FinalNormalizationScale
        | GraphParameterRole::OutputProjectionBias => {
            Err(ParameterInitializationError::PlanMismatch)
        }
    }
}

fn filled_values(
    descriptor: &ParameterShapeDescriptor,
    value: f32,
) -> Result<Vec<f32>, ParameterInitializationError> {
    let length = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    values.resize(length, value);
    Ok(values)
}

/// Scales one normal sample by its role factor using one non-inlined binary32 multiplication.
#[must_use]
#[inline(never)]
pub fn multiply32(left: f32, right: f32) -> f32 {
    left * right
}

#[cfg(test)]
mod when_a_parameter_generation_is_initialized;
