//! Engine-owned selected PRNG-001 matrix slices, independent of optimizer state or policy.

use crate::configuration::{GraphParameterRole, ModelConfiguration, ParameterShapePlan};
use crate::random_number_generation::{StrictNormalMath, indexed_neuron_reset_normal};

use super::ParameterInitializationError;

/// The three exact FP32 weight slices for one authenticated reset coordinate.
#[derive(Debug, PartialEq)]
pub struct NeuronResetWeights {
    up_row: Vec<f32>,
    gate_row: Vec<f32>,
    down_column: Vec<f32>,
}

impl NeuronResetWeights {
    /// Returns the selected up-projection row in model-index order.
    #[must_use]
    pub fn up_row(&self) -> &[f32] {
        &self.up_row
    }

    /// Returns the selected gate-projection row in model-index order.
    #[must_use]
    pub fn gate_row(&self) -> &[f32] {
        &self.gate_row
    }

    /// Returns the selected down-projection column in model-index order.
    #[must_use]
    pub fn down_column(&self) -> &[f32] {
        &self.down_column
    }
}

/// Materializes one complete selected slice through the existing strict normal sampler/scales.
///
/// The composition owner authenticates the source seed and the prior-plus-one reset generation.
/// This engine operation checks every shape/address before allocating and never changes parameters.
///
/// # Errors
///
/// Returns a typed shape, address, strict-math, allocation or nonfinite refusal with no partial value.
pub fn materialize_neuron_reset_weights(
    model: &ModelConfiguration,
    parameter_seed: u64,
    block_number: u64,
    intermediate_index: u64,
    neuron_reset_generation: u32,
) -> Result<NeuronResetWeights, ParameterInitializationError> {
    let width = u64::try_from(model.model_width())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let block_count = u64::try_from(model.block_count())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    if block_number >= block_count || intermediate_index >= intermediate_width {
        return Err(ParameterInitializationError::PlanMismatch);
    }
    let plan = ParameterShapePlan::new(model);
    let first_matrix = row_major_element(block_number, 1, 3)?;
    let last_element = width
        .checked_mul(intermediate_width)
        .and_then(|value| value.checked_sub(1))
        .ok_or(ParameterInitializationError::ExtentUnrepresentable)?;
    crate::random_number_generation::neuron_reset_address(
        first_matrix + 2,
        neuron_reset_generation,
        last_element,
        255,
    )?;
    let mut math = StrictNormalMath::admit()?;
    let mut materialize = |matrix| {
        let descriptor = plan.matrix_descriptor(matrix)?;
        let scale = super::initialization::effective_scale(model, descriptor.graph_role())?;
        let length = usize::try_from(width)
            .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(length)
            .map_err(|_| ParameterInitializationError::AllocationFailed)?;
        for model_index in 0..width {
            let element =
                if descriptor.graph_role() == GraphParameterRole::BlockDownProjectionWeight {
                    row_major_element(model_index, intermediate_index, intermediate_width)?
                } else {
                    row_major_element(intermediate_index, model_index, width)?
                };
            let normal = indexed_neuron_reset_normal(
                parameter_seed,
                matrix,
                neuron_reset_generation,
                element,
                &mut math,
            )?;
            let value = super::initialization::multiply32(normal, scale);
            if !value.is_finite() {
                return Err(ParameterInitializationError::NonFiniteValue);
            }
            values.push(value);
        }
        Ok::<_, ParameterInitializationError>(values)
    };
    Ok(NeuronResetWeights {
        up_row: materialize(first_matrix)?,
        gate_row: materialize(first_matrix + 1)?,
        down_column: materialize(first_matrix + 2)?,
    })
}

fn row_major_element(
    row: u64,
    column: u64,
    width: u64,
) -> Result<u64, ParameterInitializationError> {
    row.checked_mul(width)
        .and_then(|value| value.checked_add(column))
        .ok_or(ParameterInitializationError::ExtentUnrepresentable)
}
