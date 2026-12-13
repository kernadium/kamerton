//! Consumer-owned bounded read port over one immutable binary32 gradient generation.

use core::fmt;

use kamerton_contracts::v1::TensorShape;

use crate::configuration::ParameterShapePlan;
use crate::data_type::validate_binary32_finite;

use super::OptimizerStepError;

const VALIDATION_BLOCK_SIZE: usize = 1024;

/// A gradient source could not satisfy one complete bounded observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptimizerGradientSourceError;

impl fmt::Display for OptimizerGradientSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("optimizer gradient source is unavailable")
    }
}

impl std::error::Error for OptimizerGradientSourceError {}

/// One provider-observed gradient name and shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerGradientDescriptor {
    canonical_name: String,
    shape: TensorShape,
}

impl OptimizerGradientDescriptor {
    /// Owns one source-observed canonical name and checked shape.
    #[must_use]
    pub fn new(canonical_name: String, shape: TensorShape) -> Self {
        Self {
            canonical_name,
            shape,
        }
    }

    /// Returns the source-observed canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the source-observed checked gradient shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }
}

/// Bounded optimizer-owned observations over one immutable binary32 gradient generation.
pub trait OptimizerGradientSource {
    /// Observes the complete number of gradients.
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError>;

    /// Observes the parameter generation from which these gradients were computed.
    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError>;

    /// Observes one gradient descriptor in canonical parameter order.
    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError>;

    /// Copies one complete requested gradient block.
    fn copy_gradient_block(
        &self,
        gradient_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), OptimizerGradientSourceError>;
}

pub(super) fn authenticate_gradients(
    plan: &ParameterShapePlan,
    source: &dyn OptimizerGradientSource,
) -> Result<String, OptimizerStepError> {
    let initial_count = source.gradient_count()?;
    if initial_count != plan.parameter_count() {
        return Err(OptimizerStepError::GradientInventoryMismatch);
    }
    let initial_generation = source.source_parameter_generation_id()?;
    let mut scratch = [f32::NAN; VALIDATION_BLOCK_SIZE];
    for gradient_index in 0..plan.parameter_count() {
        let expected = plan.descriptor(gradient_index)?;
        let observed = source.descriptor(gradient_index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStepError::GradientInventoryMismatch);
        }
        validate_gradient_values(
            source,
            gradient_index,
            expected.shape().element_count(),
            &mut scratch,
        )?;
    }
    let final_generation = source.source_parameter_generation_id()?;
    if source.gradient_count()? != initial_count || final_generation != initial_generation {
        return Err(OptimizerStepError::GradientSourceChanged);
    }
    Ok(initial_generation)
}

fn validate_gradient_values(
    source: &dyn OptimizerGradientSource,
    gradient_index: u64,
    element_count: u64,
    scratch: &mut [f32; VALIDATION_BLOCK_SIZE],
) -> Result<(), OptimizerStepError> {
    let mut element_offset = 0_u64;
    while element_offset < element_count {
        let count = usize::try_from((element_count - element_offset).min(scratch.len() as u64))
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let block = &mut scratch[..count];
        block.fill(f32::NAN);
        source.copy_gradient_block(gradient_index, element_offset, block)?;
        if block
            .iter()
            .copied()
            .any(|value| validate_binary32_finite(value).is_err())
        {
            return Err(OptimizerStepError::NonFinite("gradient"));
        }
        element_offset = element_offset
            .checked_add(count as u64)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    }
    Ok(())
}
