//! Independent witnesses for rust_burn's complete resident first residual block.

use std::error::Error;

use super::when_engine_initialization_is_exercised_tests::configuration;
use super::when_projection_training_is_exercised_tests::{
    assert_bfloat16_bits, assert_binary32_bits,
    assert_binary32_weight_gradient_within_reference_derived_floor, read_parameter_matrix,
};
use super::*;

pub(in crate::engine) use super::manual_reference::block as reference;

#[test]
fn should_refuse_host_owner_when_residual_block_training_is_requested() -> Result<(), Box<dyn Error>>
{
    // Given: a complete generation initialized on the retained host-only route.
    let engine = initialize(
        &configuration()?,
        &crate::test_support::initialization_input(0)?,
    )?;
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let result_gradient = [1.0_f32, 2.0, 3.0, 4.0];

    // When: the ROCm-only residual-block segment receives that owner.
    let observed = execute_first_residual_block_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &result_gradient,
    );

    // Then: it refuses before selecting or synchronizing a physical device.
    assert_eq!(
        observed,
        Err(BurnResidualBlockTrainingError::ProjectionPrerequisite {
            source: BurnProjectionTrainingError::RmsNormPrerequisite {
                source: BurnRmsNormTrainingError::WrongRuntimeRoute,
            },
        })
    );
    Ok(())
}

#[test]
fn should_match_independent_manual_values_when_first_residual_block_trains()
-> Result<(), Box<dyn Error>> {
    // Given: one complete physical ROCm generation and an asymmetric block-gradient witness.
    let configuration = crate::test_support::with_execution(
        configuration()?,
        &crate::process::test_admitted_execution(),
    )?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    engine.select_exact_wiring_route();
    let residual_stream = [3.0_f32, 4.0, 3.0, 4.0];
    let result_gradient = [1.0_f32, 2.0, 3.0, 4.0];
    let normalization_scale =
        reference::read_parameter_vector(&engine, "blocks.00000000.normalization_scale")?;
    // This full-block fixture deliberately exercises the initializer's unit RMS gain. The shared
    // RMS reverse tests cover nonunit gains; do not misdescribe this graph witness as doing so.
    assert_binary32_bits(&normalization_scale, &[1.0, 1.0]);
    let up_weight = read_parameter_matrix(&engine, "blocks.00000000.up_projection.weight")?;
    let gate_weight = read_parameter_matrix(&engine, "blocks.00000000.gate_projection.weight")?;
    let down_weight = read_parameter_matrix(&engine, "blocks.00000000.down_projection.weight")?;
    let expected = reference::evaluate(
        &residual_stream,
        &result_gradient,
        configuration.model_configuration().rms_epsilon() as f32,
        &normalization_scale,
        &up_weight,
        &gate_weight,
        &down_weight,
    );

    // When: Burn executes the whole block on one tape and reads only terminal values.
    let observed = execute_first_residual_block_bf16_training_unregistered(
        &engine,
        &residual_stream,
        &result_gradient,
    )?;

    // Then: stored activations and all independently expanded gradients match their contracts.
    assert_eq!(observed.residual_shape().dimensions(), &[2, 2]);
    assert_eq!(
        observed.parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_bfloat16_bits(
        observed.next_residual_stream(),
        &expected.next_residual_stream,
    );
    assert_bfloat16_bits(
        observed.residual_stream_gradient(),
        &expected.residual_stream_gradient,
    );
    assert_binary32_bits(
        observed.normalization_scale_gradient(),
        &expected.normalization_scale_gradient,
    );
    assert_binary32_weight_gradient_within_reference_derived_floor(
        observed.up_projection_weight_gradient(),
        &expected.up_weight_gradient.values,
        &expected.up_weight_gradient.absolute_term_sums,
    );
    assert_binary32_weight_gradient_within_reference_derived_floor(
        observed.gate_projection_weight_gradient(),
        &expected.gate_weight_gradient.values,
        &expected.gate_weight_gradient.absolute_term_sums,
    );
    assert_binary32_weight_gradient_within_reference_derived_floor(
        observed.down_projection_weight_gradient(),
        &expected.down_weight_gradient.values,
        &expected.down_weight_gradient.absolute_term_sums,
    );
    assert_eq!(observed.activation_data_type().identifier(), "bf16");
    assert_eq!(observed.parameter_data_type().identifier(), "fp32");
    assert_eq!(observed.fusion_enabled(), cfg!(feature = "fusion"));
    Ok(())
}
