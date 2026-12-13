//! Exact CPU and HIP initialization KATs for rust_cubecl's typed blockwise-q8 state.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use cubecl::prelude::{Client, CubeElement};
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::test_support::{configuration, create_optimizer_state, optimizer_configuration};
use super::{InitializedCubeClEngine, initialize};
use crate::optimizer::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentKind, OptimizerMomentState,
    OptimizerMomentStorageKind, OptimizerStateError, OptimizerStateTensor,
};
use crate::{CubeClOptimizerAllocation, CubeClOptimizerState};

// Exact current OPT-STATE-001 payload identities.
const SIGNED_CODEBOOK_SHA256: &str =
    "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c";
const UNSIGNED_CODEBOOK_SHA256: &str =
    "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821";

#[test]
fn should_publish_exact_hybrid_state_when_cpu_adapter_executes() -> Result<(), Box<dyn Error>> {
    // Given: five independently eligible 4096-element matrices on the CPU comparison route.
    let configuration = configuration(64, 64, 64, 1, 64, true)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let engine = initialize(
        &device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: the complete hybrid state is constructed through the rust_cubecl allocation port.
    let state = create_optimizer_state(&engine, &optimizer)?;

    // Then: every q8 code/scale descriptor and initialized device byte is exact.
    assert_hybrid_state(&device.client(), &engine, &state)
}

#[cfg(feature = "hip")]
#[test]
fn should_publish_exact_hybrid_state_when_hip_adapter_executes() -> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: the same eligible inventory on the physical CubeCL HIP route.
    let configuration = configuration(64, 64, 64, 1, 64, true)?;
    let device = cubecl::Device::Hip(AmdDevice::default());
    let engine = initialize(
        &device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let optimizer = optimizer_configuration(OptimizerVariant::HybridBlockwiseAdamW8Bit)?;

    // When: resident q8 codes and scales are initialized on the selected AMD device.
    let state = create_optimizer_state(&engine, &optimizer)?;

    // Then: physical readback proves the complete exact state rather than a host substitute.
    assert_hybrid_state(&device.client(), &engine, &state)
}

fn assert_hybrid_state(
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
        "output_projection.bias",
    ];
    assert_eq!(
        state.optimizer_variant(),
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    );
    assert_eq!(
        state.parameter_generation_id(),
        engine.parameter_generation_id().as_str()
    );
    assert_eq!(state.parameter_states().len(), expected_names.len());
    for (index, (parameter, expected_name)) in state
        .parameter_states()
        .iter()
        .zip(expected_names)
        .enumerate()
    {
        assert_eq!(
            parameter.parameter_descriptor().canonical_name(),
            expected_name
        );
        if [0, 2, 3, 4, 6].contains(&index) {
            assert_q8_moment(
                client,
                parameter.first_moment(),
                expected_name,
                parameter.parameter_descriptor().shape(),
                OptimizerMomentKind::First,
            )?;
            assert_q8_moment(
                client,
                parameter.second_moment(),
                expected_name,
                parameter.parameter_descriptor().shape(),
                OptimizerMomentKind::Second,
            )?;
        } else {
            assert_binary32_moment(
                client,
                parameter.first_moment(),
                expected_name,
                "first_moment",
            )?;
            assert_binary32_moment(
                client,
                parameter.second_moment(),
                expected_name,
                "second_moment",
            )?;
        }
    }
    let ages = state.cohort_ages();
    assert_eq!(ages.cohort_count(), 320);
    assert_eq!(
        read_binary32_bits(client, ages.first_beta_product())?,
        vec![0x3f80_0000; 320]
    );
    assert_eq!(
        read_binary32_bits(client, ages.second_beta_product())?,
        vec![0x3f80_0000; 320]
    );
    let update_count = client
        .read_one(ages.update_count().allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(u64::from_bytes(&update_count), [0]);
    Ok(())
}

fn assert_q8_moment(
    client: &Client,
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
    parameter_name: &str,
    parameter_shape: &TensorShape,
    kind: OptimizerMomentKind,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        moment.storage_kind(),
        OptimizerMomentStorageKind::BlockwiseQ8
    );
    let q8 = require_q8(moment)?;
    assert_eq!(q8.moment_kind(), kind);
    assert_eq!(q8.block_size(), 256);
    let (suffix, zero_code, codebook_sha256) = match kind {
        OptimizerMomentKind::First => ("first_moment", 127_u8, SIGNED_CODEBOOK_SHA256),
        OptimizerMomentKind::Second => ("second_moment", 0_u8, UNSIGNED_CODEBOOK_SHA256),
    };
    assert_eq!(q8.codebook_payload_sha256(), codebook_sha256);
    assert_eq!(
        q8.moment_code().descriptor().canonical_name(),
        format!("{parameter_name}.{suffix}.moment_code")
    );
    assert_eq!(
        q8.moment_code().descriptor().data_type(),
        ElementDataType::Unsigned8
    );
    assert_eq!(q8.moment_code().descriptor().shape(), parameter_shape);
    assert_eq!(parameter_shape.element_count(), 4096);
    assert_eq!(
        read_unsigned8(client, q8.moment_code())?,
        vec![zero_code; 4096]
    );
    assert_eq!(
        q8.moment_scale().descriptor().canonical_name(),
        format!("{parameter_name}.{suffix}.moment_scale")
    );
    assert_eq!(
        q8.moment_scale().descriptor().data_type(),
        ElementDataType::Binary32
    );
    assert_eq!(q8.moment_scale().descriptor().shape().dimensions(), [16]);
    assert_eq!(read_binary32_bits(client, q8.moment_scale())?, [0; 16]);
    Ok(())
}

fn assert_binary32_moment(
    client: &Client,
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
    parameter_name: &str,
    suffix: &str,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(moment.storage_kind(), OptimizerMomentStorageKind::Binary32);
    let tensor = moment
        .binary32()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)?;
    assert_eq!(
        tensor.descriptor().canonical_name(),
        format!("{parameter_name}.{suffix}")
    );
    let expected_count = usize::try_from(tensor.descriptor().shape().element_count())?;
    assert_eq!(read_binary32_bits(client, tensor)?, vec![0; expected_count]);
    Ok(())
}

fn require_q8(
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
) -> Result<&OptimizerBlockwiseQ8MomentState<CubeClOptimizerAllocation>, OptimizerStateError> {
    moment
        .blockwise_q8()
        .ok_or(OptimizerStateError::ParameterPlanMismatch)
}

fn read_unsigned8(
    client: &Client,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = client
        .read_one(tensor.allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    Ok(u8::from_bytes(&bytes).to_vec())
}

fn read_binary32_bits(
    client: &Client,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let bytes = client
        .read_one(tensor.allocation().tensor().handle.clone())
        .map_err(|error| error.to_string())?;
    Ok(f32::from_bytes(&bytes)
        .iter()
        .map(|value| value.to_bits())
        .collect())
}
