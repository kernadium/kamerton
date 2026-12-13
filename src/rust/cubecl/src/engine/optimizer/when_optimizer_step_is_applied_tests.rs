//! Resident rust_cubecl optimizer-step known-answer, ownership, and refusal tests.

use super::optimizer_step_readback::*;

use crate::golden;

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;

use super::test_support::{
    configuration, constant_engine, create_optimizer_state, next_generation,
};
use super::{
    CubeClGraphBackwardResult, CubeClGraphTarget, InitializedCubeClEngine, backward, forward,
    initialize,
};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};
use crate::{CubeClOptimizerState, apply_step};

#[test]
fn should_match_first_step_kat_when_adamw32_candidate_is_built() -> Result<(), Box<dyn Error>> {
    // Given: a biased scalar model with an exact unit bias gradient and fresh optimizer state.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.0, 0.5)?;
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let state = create_optimizer_state(&engine, &optimizer)?;
    let shape = TensorShape::new(&[1, 1])?;
    let prediction = forward(&mut engine, workload, &shape, &[3.0], "optimizer-adamw32")?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0],
        },
        "optimizer-adamw32",
    )?;
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[])?;

    // When: one complete private resident candidate is built from that gradient generation.
    let candidate = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next_generation("when_optimizer_step_is_applied_tests:1")?,
    )?;

    // Then: bias correction yields the exact first-step bias and moment known answers.
    let bias_index = candidate
        .parameter_registry()
        .entries()
        .iter()
        .position(|entry| entry.canonical_name() == "output_projection.bias")
        .ok_or("missing output bias")?;
    assert_eq!(
        read_parameter(&engine, candidate.parameter_registry(), bias_index)?[0].to_bits(),
        0x3efa_e148
    );
    let moments = &candidate.optimizer_state().parameter_states()[bias_index];
    assert_eq!(
        read_binary32(&engine, moments.first_moment())?[0].to_bits(),
        0x3dcc_ccd0
    );
    assert_eq!(
        read_binary32(&engine, moments.second_moment())?[0].to_bits(),
        0x3a83_1200
    );
    assert_eq!(read_update_count(&engine, candidate.optimizer_state())?, 1);
    assert_eq!(
        candidate.optimizer_state().parameter_generation_id(),
        candidate.parameter_registry().generation_id().as_str()
    );
    assert_ne!(
        candidate.parameter_registry().generation_id(),
        engine.parameter_registry().generation_id()
    );

    // And: candidate construction did not mutate either authenticated source owner.
    assert_eq!(
        read_parameter(&engine, engine.parameter_registry(), bias_index)?[0].to_bits(),
        0x3f00_0000
    );
    assert_eq!(read_update_count(&engine, &state)?, 0);
    Ok(())
}

#[test]
fn should_preserve_sources_when_parameter_generation_is_stale() -> Result<(), Box<dyn Error>> {
    // Given: gradients from one generation and independently owned state for another generation.
    let configuration = configuration(1, 1, 1, 1, 1, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut source = constant_engine(&configuration, 0.0, 0.5)?;
    let target = constant_engine(&configuration, 0.25, 0.5)?;
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let state = create_optimizer_state(&target, &optimizer)?;
    let shape = TensorShape::new(&[1, 1])?;
    let prediction = forward(&mut source, workload, &shape, &[3.0], "optimizer-stale")?;
    let reverse = backward(
        &mut source,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0],
        },
        "optimizer-stale",
    )?;
    let freeze = OptimizerFreezeSelection::new(&target.model_configuration(), &[])?;
    let original_generation = target.parameter_generation_id().as_str().to_owned();

    // When: the mismatched generation is refused before a candidate launch.
    let observed = apply_step(
        &target,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next_generation("when_optimizer_step_is_applied_tests:2")?,
    );

    // Then: neither source owner changed and no partial candidate was exposed.
    assert!(matches!(
        observed,
        Err(OptimizerStepError::ParameterGenerationMismatch)
    ));
    assert_eq!(
        target.parameter_generation_id().as_str(),
        original_generation
    );
    assert_eq!(read_update_count(&target, &state)?, 0);
    Ok(())
}

#[test]
fn should_advance_only_root_receipt_when_every_cohort_is_frozen() -> Result<(), Box<dyn Error>> {
    // Given: a valid gradient generation and a request that freezes every complete cohort.
    let configuration = configuration(2, 3, 4, 2, 2, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, 0.125, 0.05)?;
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let state = create_optimizer_state(&engine, &optimizer)?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let prediction = forward(
        &mut engine,
        workload,
        &input_shape,
        &[0.25, -0.75],
        "optimizer-frozen",
    )?;
    let target_shape = TensorShape::new(&[1, 2])?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[-0.5, 0.25],
        },
        "optimizer-frozen",
    )?;
    let ordinals = (0..state.cohort_ages().cohort_count()).collect::<Vec<_>>();
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &ordinals)?;
    let source_parameters = read_all_parameters(&engine, engine.parameter_registry())?;

    // When: the all-frozen step is completed under a runner-supplied next generation.
    let next = next_generation("when_optimizer_step_is_applied_tests:3")?;
    let candidate = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next,
    )?;

    // Then: parameters and cohort products are bit-identical, so the content fingerprint is
    // unchanged, while the supplied generation replaces the source one and update_count advances.
    assert_eq!(candidate.parameter_registry().generation_id(), &next);
    assert_ne!(
        candidate.parameter_registry().generation_id(),
        engine.parameter_registry().generation_id()
    );
    assert!(
        candidate
            .parameter_registry()
            .parameter_fingerprint()
            .is_none()
    );
    assert_eq!(
        parameter_bits(&engine, candidate.parameter_registry())?,
        source_parameters
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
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
                .all(|value| value.to_bits() == 1.0_f32.to_bits())
        );
    }
    assert_eq!(read_update_count(&engine, candidate.optimizer_state())?, 1);
    Ok(())
}

#[test]
fn should_match_canonical_q8_artifact_when_hybrid_candidate_is_built() -> Result<(), Box<dyn Error>>
{
    // Given: canonical case 3's retained apply01 inputs, independent of rust_cubecl graph arithmetic.
    let config = golden_bytes("configuration")?;
    let configuration = kamerton_configuration::validate_configuration(
        kamerton_configuration::parse_configuration(
            &config,
            u64::try_from(config.len())?,
            &kamerton_cryptography::sha256_hex(&config),
        )?,
    )?;
    let parameters = golden_bytes("apply01_starting_parameters")?;
    let engine = super::capture_training_parameters(
        &cubecl::Device::Cpu(CpuDevice),
        &configuration,
        (
            &parameters,
            u64::try_from(parameters.len())?,
            &kamerton_cryptography::sha256_hex(&parameters),
        ),
        super::CubeClParameterGenerationId::parse(
            "e8e9f205b376e2a78fd8ea3ccb7a25e7705da653fb6f58e8049593b159f9ab73",
        )
        .ok_or("canonical generation")?,
    )?;
    let descriptor = golden_bytes("apply01_starting_optimizer_state")?;
    let state_bytes = golden_bytes("apply01_starting_optimizer_state_tensorpack")?;
    let ledger = golden_bytes("apply01_starting_neuron_reset_ledger")?;
    let port = crate::CubeClOptimizerAllocationPort::new(&engine);
    let (state, ledger) = crate::optimizer::load_state(
        &configuration,
        engine.parameter_registry(),
        crate::optimizer::OptimizerStateLoadArtifacts::new(
            &descriptor,
            &state_bytes,
            &ledger,
            u64::try_from(descriptor.len())?,
            &kamerton_cryptography::sha256_hex(&descriptor),
        ),
        &port,
    )?
    .into_parts();
    let gradients = golden_bytes("apply01_expected_gradient_snapshot")?;
    let gradient = super::adopt_gradient_snapshot(
        &engine,
        (
            &gradients,
            u64::try_from(gradients.len())?,
            &kamerton_cryptography::sha256_hex(&gradients),
        ),
    )?;
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[])?;

    // When: rust_cubecl executes the resident update from those authenticated artifacts.
    let candidate = apply_step(
        &engine,
        configuration.optimizer_configuration().ok_or("optimizer")?,
        (&gradient, &state),
        &freeze,
        &next_generation("when_optimizer_step_is_applied_tests:4")?,
    )?;
    let observed = crate::optimizer::dump_state(
        &configuration,
        candidate.parameter_registry(),
        candidate.optimizer_state(),
        &ledger,
        &port,
    )?;

    // Then: all persisted moment codes, scales, binary32 moments and ages match the retained KAT.
    let expected = golden_bytes("apply01_next_optimizer_state_tensorpack")?;
    assert_eq!(observed.state_tensorpack_bytes(), expected);
    assert_eq!(read_update_count(&engine, candidate.optimizer_state())?, 1);
    Ok(())
}

#[test]
fn should_preserve_frozen_q8_block_when_neighboring_cohorts_are_active()
-> Result<(), Box<dyn Error>> {
    // Given: the first four input-projection rows frozen and later rows carrying gradients.
    let (engine, optimizer, state, reverse) = hybrid_sources()?;
    let gradient = reverse.gradient_registry().entries()[0].values();
    assert!(gradient[256..].iter().any(|value| value.to_bits() != 0));
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[0, 1, 2, 3])?;
    let current = &state.parameter_states()[0];
    let current_first = current.first_moment().blockwise_q8().ok_or("first q8")?;
    let old_codes = read_u8(&engine, current_first.moment_code().allocation().tensor())?;
    let old_scales = read_f32(&engine, current_first.moment_scale().allocation().tensor())?;
    let old_parameters = read_parameter(&engine, engine.parameter_registry(), 0)?;

    // When: one hybrid step updates every nonfrozen cohort.
    let candidate = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &next_generation("when_optimizer_step_is_applied_tests:5")?,
    )?;

    // Then: the wholly frozen storage block is byte-identical while a neighbor advances.
    let next = candidate.optimizer_state().parameter_states()[0]
        .first_moment()
        .blockwise_q8()
        .ok_or("next first q8")?;
    let next_codes = read_u8(&engine, next.moment_code().allocation().tensor())?;
    let next_scales = read_f32(&engine, next.moment_scale().allocation().tensor())?;
    let next_parameters = read_parameter(&engine, candidate.parameter_registry(), 0)?;
    assert_eq!(&next_codes[..256], &old_codes[..256]);
    assert_eq!(next_scales[0].to_bits(), old_scales[0].to_bits());
    assert_eq!(
        next_parameters[..256]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        old_parameters[..256]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(
        next_codes[256..] != old_codes[256..]
            || next_scales[1].to_bits() != old_scales[1].to_bits()
    );
    Ok(())
}

type HybridSources = (
    InitializedCubeClEngine,
    OptimizerConfiguration,
    CubeClOptimizerState,
    CubeClGraphBackwardResult,
);

fn parameter_bits(
    engine: &InitializedCubeClEngine,
    registry: &super::CubeClParameterRegistry,
) -> Result<Vec<u32>, Box<dyn Error>> {
    Ok(read_all_parameters(engine, registry)?
        .iter()
        .map(|value| value.to_bits())
        .collect())
}

fn hybrid_sources() -> Result<HybridSources, Box<dyn Error>> {
    let configuration = configuration(64, 64, 4, 1, 2, false)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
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
    let input = (0..64)
        .map(|index| (index as f32 - 31.5) / 256.0)
        .collect::<Vec<_>>();
    let prediction = forward(
        &mut engine,
        workload,
        &input_shape,
        &input,
        "optimizer-hybrid",
    )?;
    let target_shape = TensorShape::new(&[1, 2])?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[-0.5, 0.25],
        },
        "optimizer-hybrid",
    )?;
    Ok((engine, optimizer, state, reverse))
}

fn golden_bytes(role: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(golden::read_current_golden_artifact(
        std::path::Path::new(crate::TEST_REPOSITORY_ROOT),
        "3",
        "fp32",
        role,
    )?)
}
