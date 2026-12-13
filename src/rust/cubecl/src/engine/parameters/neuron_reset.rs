//! PRNG-001 explicit-neuron-reset weight materialization for one selected update cohort.
//!
//! One coordinate names the up-projection row, the gate-projection row and the
//! down-projection column of one block-intermediate neuron. Each element is drawn with the
//! unchanged initialization sampler at its explicit-neuron-reset address (the ordinary
//! record's parameter seed as key, the matrix's random ordinal, the per-slice neuron reset
//! generation and the element's unchanged row-major index), then scaled by the unchanged
//! initialization role scale. Nothing else is initialized here; OPT-AGE-001 owns the rest of
//! the transaction.

use kamerton_configuration::ModelConfiguration;
use kamerton_host_parameters::materialize_neuron_reset_weights as materialize_shared_neuron_reset_weights;

use super::CubeClParameterInitializationError;
use super::random::neuron_reset_address;

/// The three exact binary32 weight slices of one reset cohort, in model-index order.
pub type CubeClNeuronResetWeights = kamerton_host_parameters::NeuronResetWeights;

/// Materializes one selected cohort's reset weights.
///
/// The caller authenticates the seed and the prior-plus-one neuron reset generation.
///
/// # Errors
///
/// Returns a typed shape, address, strict-math, allocation or nonfinite refusal with no partial
/// value.
pub fn materialize_neuron_reset_weights(
    model: &ModelConfiguration,
    parameter_seed: u64,
    (block_number, intermediate_index): (u64, u64),
    neuron_reset_generation: u32,
) -> Result<CubeClNeuronResetWeights, CubeClParameterInitializationError> {
    let extent = |value: i32| {
        u64::try_from(value).map_err(|_| CubeClParameterInitializationError::ExtentUnrepresentable)
    };
    let (width, intermediate_width) = (
        extent(model.model_width())?,
        extent(model.intermediate_width())?,
    );
    if block_number >= extent(model.block_count())? || intermediate_index >= intermediate_width {
        return Err(CubeClParameterInitializationError::PlanMismatch);
    }
    let up_ordinal = block_number
        .checked_mul(3)
        .and_then(|value| value.checked_add(1))
        .ok_or(CubeClParameterInitializationError::ExtentUnrepresentable)?;
    let last_element = width
        .checked_mul(intermediate_width)
        .and_then(|value| value.checked_sub(1))
        .ok_or(CubeClParameterInitializationError::ExtentUnrepresentable)?;
    // Preserve CubeCL's domain-specific address error mapping before delegating materialization.
    neuron_reset_address(up_ordinal + 2, neuron_reset_generation, last_element, 255)?;
    Ok(materialize_shared_neuron_reset_weights(
        model,
        parameter_seed,
        block_number,
        intermediate_index,
        neuron_reset_generation,
    )?)
}
