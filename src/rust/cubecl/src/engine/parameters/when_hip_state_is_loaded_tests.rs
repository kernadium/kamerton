//! Physical checkpoint adoption on the CubeCL HIP runtime: exact readback and forward-cache
//! invalidation.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use cubecl::hip::AmdDevice;
use kamerton_contracts::v1::TensorShape;

use super::test_support::configuration;
use super::{
    CubeClEngineStateDump, InitializedCubeClEngine, dump_state, forward, initialize, load_state,
};

#[test]
fn should_read_back_the_adopted_checkpoint_when_hip_loads_state() -> Result<(), Box<dyn Error>> {
    // Given: nontrivial CPU checkpoint bytes as fixture input and a fresh HIP engine.
    let LoadFixture {
        checkpoint,
        mut hip,
    } = load_fixture()?;

    // When: the checkpoint is uploaded and atomically adopted on HIP.
    load_state(&mut hip, checkpoint.bytes(), checkpoint.artifact())?;

    // Then: HIP reads the adopted checkpoint back unchanged.
    assert_eq!(dump_state(&hip)?, checkpoint);
    Ok(())
}

#[test]
fn should_drop_hip_forward_authority_when_state_is_loaded() -> Result<(), Box<dyn Error>> {
    // Given: a HIP engine with live forward authority and a checkpoint to adopt.
    let LoadFixture {
        checkpoint,
        mut hip,
    } = load_fixture()?;
    let configuration = configuration(2, 3, 4, 2, 2, true)?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let _old_forward = forward(
        &mut hip,
        *configuration.workload_configuration().ok_or("workload")?,
        &input_shape,
        &[0.25, -0.75],
        "physical-checkpoint-cache",
    )?;

    // When: the checkpoint is uploaded and atomically adopted on HIP.
    load_state(&mut hip, checkpoint.bytes(), checkpoint.artifact())?;

    // Then: the old HIP activation cache and forward authority are gone.
    assert!(hip.activation_cache().is_none());
    assert!(hip.forward_state.is_none());
    Ok(())
}

/// A nontrivial checkpoint dumped by the CPU route, used only as fixture input, and a fresh HIP
/// engine of the same configuration.
struct LoadFixture {
    checkpoint: CubeClEngineStateDump,
    hip: InitializedCubeClEngine,
}

fn load_fixture() -> Result<LoadFixture, Box<dyn Error>> {
    let configuration = configuration(2, 3, 4, 2, 2, true)?;
    let cpu = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let hip = initialize(
        &cubecl::Device::Hip(AmdDevice::default()),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    Ok(LoadFixture {
        checkpoint: dump_state(&cpu)?,
        hip,
    })
}
