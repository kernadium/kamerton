//! Boundary coverage for zero-valued rust_cubecl optimizer products and q8 blocks.

use std::error::Error;

use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;

use super::optimizer_step_readback::{read_f32, read_u8, read_update_count};
use super::test_support::{
    configuration, constant_engine, create_optimizer_state, next_generation,
};
use super::{CubeClGraphTarget, backward, forward};
use crate::apply_step;
use crate::optimizer::OptimizerFreezeSelection;

#[test]
fn should_accept_positive_zero_products_when_optimizer_betas_are_zero() -> Result<(), Box<dyn Error>>
{
    // Given: zero beta values admitted by the closed optimizer configuration domain.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let mut engine = constant_engine(&configuration, 0.25, 0.0)?;
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.0, 0.0, 1.0e-8, 0.1)?;
    let state = create_optimizer_state(&engine, &optimizer)?;
    let shape = TensorShape::new(&[1, 1])?;
    let prediction = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &shape,
        &[0.5],
        "optimizer-zero-beta",
    )?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0],
        },
        "optimizer-zero-beta",
    )?;
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[])?;

    // When: every active cohort advances from one to exact positive zero.
    let candidate = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next_generation("when_optimizer_step_boundary_is_exercised_tests:1")?,
    )?;

    // Then: zero is accepted as correction authority and remains canonical positive zero.
    for product in [
        candidate
            .optimizer_state()
            .cohort_ages()
            .first_beta_product(),
        candidate
            .optimizer_state()
            .cohort_ages()
            .second_beta_product(),
    ] {
        assert!(
            read_f32(&engine, product.allocation().tensor())?
                .iter()
                .all(|value| value.to_bits() == 0)
        );
    }
    assert_eq!(read_update_count(&engine, candidate.optimizer_state())?, 1);
    Ok(())
}

#[test]
fn should_encode_positive_zero_scale_when_active_q8_blocks_remain_zero()
-> Result<(), Box<dyn Error>> {
    // Given: a q8-eligible zero graph whose complete active gradient generation is zero.
    let configuration = configuration(64, 64, 4, 1, 2, false)?;
    let mut engine = constant_engine(&configuration, 0.0, 0.0)?;
    let optimizer = OptimizerConfiguration::new(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        0.01,
        0.9,
        0.999,
        1.0e-8,
        0.1,
    )?;
    let state = create_optimizer_state(&engine, &optimizer)?;
    let input_shape = TensorShape::new(&[1, 64])?;
    let prediction = forward(
        &mut engine,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.0; 64],
        "optimizer-zero-q8",
    )?;
    let target_shape = TensorShape::new(&[1, 2])?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[0.0, 0.0],
        },
        "optimizer-zero-q8",
    )?;
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[])?;

    // When: active zero logical moments are canonically re-encoded on the device.
    let candidate = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next_generation("when_optimizer_step_boundary_is_exercised_tests:2")?,
    )?;

    // Then: both role-specific zero codes pair only with positive-zero scales.
    let moments = &candidate.optimizer_state().parameter_states()[0];
    let first = moments.first_moment().blockwise_q8().ok_or("first q8")?;
    let second = moments.second_moment().blockwise_q8().ok_or("second q8")?;
    assert!(
        read_f32(&engine, first.moment_scale().allocation().tensor())?
            .iter()
            .all(|value| value.to_bits() == 0)
    );
    assert!(
        read_f32(&engine, second.moment_scale().allocation().tensor())?
            .iter()
            .all(|value| value.to_bits() == 0)
    );
    assert!(
        read_u8(&engine, first.moment_code().allocation().tensor())?
            .iter()
            .all(|code| *code == 127)
    );
    assert!(
        read_u8(&engine, second.moment_code().allocation().tensor())?
            .iter()
            .all(|code| *code == 0)
    );
    Ok(())
}
