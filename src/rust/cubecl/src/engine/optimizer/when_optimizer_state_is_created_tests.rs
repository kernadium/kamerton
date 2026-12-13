//! Device-backed AdamW32 state KATs through the rust_cubecl CubeCL adapter.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use cubecl::prelude::{Client, CubeElement};
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::ElementDataType;

use super::test_support::{configuration, create_optimizer_state, optimizer_configuration};
use super::{InitializedCubeClEngine, initialize};
use crate::CubeClOptimizerState;
use crate::optimizer::{OptimizerMomentState, OptimizerStateError};

#[test]
fn should_publish_complete_resident_adamw32_state_when_cpu_adapter_executes()
-> Result<(), Box<dyn Error>> {
    // Given: an asymmetric initialized rust_cubecl generation and valid AdamW32 configuration.
    let configuration = configuration(2, 3, 1, 1, 1, false)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let engine = initialize(
        &device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: the backend-neutral optimizer facade consumes rust_cubecl parameter and allocation ports.
    let state = create_optimizer_state(&engine, &optimizer)?;

    // Then: the independently expected inventory, generation, ages, and bits are exact.
    assert_state(&device.client(), &engine, &state)?;
    Ok(())
}

#[test]
fn should_add_bias_moments_without_adding_cohort_when_cpu_adapter_executes()
-> Result<(), Box<dyn Error>> {
    // Given: an rust_cubecl generation whose output projection owns the optional bias.
    let configuration = configuration(2, 3, 1, 1, 1, true)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let engine = initialize(
        &device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: complete fresh state is allocated for that exact generation.
    let state = create_optimizer_state(&engine, &optimizer)?;

    // Then: the bias has two +0 moments while sharing the output cohort already counted in C.
    assert_eq!(state.parameter_states().len(), 8);
    let bias = &state.parameter_states()[7];
    assert_eq!(
        bias.parameter_descriptor().canonical_name(),
        "output_projection.bias"
    );
    assert_moment(
        &device.client(),
        bias,
        require_binary32(bias.first_moment())?,
        "output_projection.bias.first_moment",
    )?;
    assert_moment(
        &device.client(),
        bias,
        require_binary32(bias.second_moment())?,
        "output_projection.bias.second_moment",
    )?;
    assert_eq!(state.cohort_ages().cohort_count(), 11);
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_publish_complete_resident_adamw32_state_when_hip_adapter_executes()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: the same asymmetric generation initialized on the physical CubeCL HIP route.
    let configuration = configuration(2, 3, 1, 1, 1, false)?;
    let device = cubecl::Device::Hip(AmdDevice::default());
    let engine = initialize(
        &device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = optimizer_configuration(OptimizerVariant::AdamW32)?;

    // When: fresh state is allocated and initialized on that exact runtime client.
    let state = create_optimizer_state(&engine, &optimizer)?;

    // Then: device readback proves the complete canonical state and exact initial bits.
    assert_state(&device.client(), &engine, &state)?;
    Ok(())
}

fn assert_state(
    client: &Client,
    engine: &InitializedCubeClEngine,
    state: &CubeClOptimizerState,
) -> Result<(), Box<dyn Error>> {
    let expected_names = [
        "input_projection.weight",
        "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "final_normalization.normalization_scale",
        "output_projection.weight",
    ];
    assert_eq!(state.optimizer_variant(), OptimizerVariant::AdamW32);
    assert_eq!(
        state.parameter_generation_id(),
        engine.parameter_generation_id().as_str()
    );
    assert_eq!(state.parameter_states().len(), expected_names.len());
    for (parameter, expected_name) in state.parameter_states().iter().zip(expected_names) {
        assert_eq!(
            parameter.parameter_descriptor().canonical_name(),
            expected_name
        );
        assert_moment(
            client,
            parameter,
            require_binary32(parameter.first_moment())?,
            &format!("{expected_name}.first_moment"),
        )?;
        assert_moment(
            client,
            parameter,
            require_binary32(parameter.second_moment())?,
            &format!("{expected_name}.second_moment"),
        )?;
    }
    let ages = state.cohort_ages();
    assert_eq!(ages.cohort_count(), 11);
    assert_binary32_bits(client, ages.first_beta_product(), &[0x3F80_0000; 11])?;
    assert_binary32_bits(client, ages.second_beta_product(), &[0x3F80_0000; 11])?;
    assert_eq!(
        ages.update_count().descriptor().canonical_name(),
        "optimizer_state.update_count"
    );
    assert!(
        ages.update_count()
            .descriptor()
            .shape()
            .dimensions()
            .is_empty()
    );
    assert_eq!(
        ages.update_count().descriptor().data_type(),
        ElementDataType::Unsigned64
    );
    let update_bytes = client
        .read_one(ages.update_count().allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(u64::from_bytes(&update_bytes), [0]);
    Ok(())
}

fn assert_moment(
    client: &Client,
    parameter: &crate::optimizer::OptimizerParameterMomentState<crate::CubeClOptimizerAllocation>,
    moment: &crate::optimizer::OptimizerStateTensor<crate::CubeClOptimizerAllocation>,
    expected_name: &str,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(moment.descriptor().canonical_name(), expected_name);
    assert_eq!(
        moment.descriptor().shape(),
        parameter.parameter_descriptor().shape()
    );
    assert_eq!(moment.descriptor().data_type(), ElementDataType::Binary32);
    let count = usize::try_from(moment.descriptor().shape().element_count())?;
    assert_binary32_bits(client, moment, &vec![0; count])
}

fn assert_binary32_bits(
    client: &Client,
    tensor: &crate::optimizer::OptimizerStateTensor<crate::CubeClOptimizerAllocation>,
    expected: &[u32],
) -> Result<(), Box<dyn Error>> {
    let bytes = client
        .read_one(tensor.allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    let observed = f32::from_bytes(&bytes)
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(observed, expected);
    Ok(())
}

fn require_binary32(
    moment: &OptimizerMomentState<crate::CubeClOptimizerAllocation>,
) -> Result<
    &crate::optimizer::OptimizerStateTensor<crate::CubeClOptimizerAllocation>,
    OptimizerStateError,
> {
    moment
        .binary32()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)
}
