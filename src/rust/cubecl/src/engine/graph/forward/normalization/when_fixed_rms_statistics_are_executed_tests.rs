//! Actual graph statistics and final storage for exact nonuniform RMS fixtures.

use std::error::Error;

use super::super::super::graph_storage::GraphStorageDataType;
use super::*;
use crate::engine::graph_storage_assertions::{
    read_values, require_bits, run_fixed_rms_matrix, stored_value,
};
use crate::graph_support::upload_tensor;
use crate::{CubeClGraphError, CubeClGraphStage};

#[test]
fn should_preserve_exact_graph_statistics_and_stores_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: CPU client and graph normalization test cases.
    // When: evaluating graph statistics and stores on CPU.
    // Then: exact statistics match reference storage.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_graph_statistics(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_exact_graph_statistics_and_stores_on_hip() -> Result<(), Box<dyn Error>> {
    // Given: HIP client and graph normalization test cases.
    // When: evaluating graph statistics and stores on HIP.
    // Then: exact statistics match reference storage.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_graph_statistics(&client)
}

fn require_graph_statistics(client: &Client) -> Result<(), Box<dyn Error>> {
    run_fixed_rms_matrix(
        client,
        require_statistics_case,
        require_statistics_failure_priority,
    )
}

fn require_statistics_case(
    client: &Client,
    storage: GraphStorageDataType,
    batch: usize,
    width: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: signed unit residuals: every square is one, epsilon3 makes inverse exactly0.5.
    let shape = TensorShape::new(&[batch as u64, width as u64])?;
    let values: Vec<_> = (0..batch * width)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let residual = ResidentTensor::new(
        shape,
        storage.upload(
            client,
            &[batch, width],
            &values,
            CubeClGraphStage::RmsNormalized,
        )?,
        storage,
    );
    let scales: Vec<_> = (0..width)
        // Exact 1 + 2^-8 retains the halfway BF16-rounding fixture's original FP32 bits.
        .map(|column| {
            if column % 2 == 0 {
                1.0 + 1.0 / 256.0
            } else {
                -0.25
            }
        })
        .collect();
    let scale = upload_tensor(client, &[width], &scales)?;
    let expected: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            stored_value(
                storage,
                (value * 0.5) * stored_value(storage, scales[index % width]),
            )
        })
        .collect();
    for _ in 0..2 {
        // When: the actual graph normalizes using its compute-scale ingress and declared stores.
        let result = rms_norm(client, &residual, &scale, 3.0)?;
        // Then: wide statistics and one final activation store remain exact and repeatable.
        assert_eq!(
            result.mean_square.storage_data_type(),
            GraphStorageDataType::Binary32
        );
        assert_eq!(
            result.inverse_root_mean_square.storage_data_type(),
            GraphStorageDataType::Binary32
        );
        require_bits(
            &read_values(client, &result.mean_square)?,
            &vec![1.0; batch],
        );
        require_bits(
            &read_values(client, &result.inverse_root_mean_square)?,
            &vec![0.5; batch],
        );
        assert_eq!(result.normalized.storage_data_type(), storage);
        require_bits(&read_values(client, &result.normalized)?, &expected);
        require_bits(&read_values(client, &residual)?, &values);
    }
    Ok(())
}

fn require_statistics_failure_priority(
    client: &Client,
    storage: GraphStorageDataType,
) -> Result<(), Box<dyn Error>> {
    // Given: finite BF16-exact input whose square overflows, before any root/normalized failure.
    let residual = ResidentTensor::new(
        TensorShape::new(&[1, 1])?,
        storage.upload(
            client,
            &[1, 1],
            &[f32::from_bits(0x7F7F_0000)],
            CubeClGraphStage::RmsNormalized,
        )?,
        storage,
    );
    let scale = upload_tensor(client, &[1], &[1.0])?;
    let result = rms_norm(client, &residual, &scale, f64::from(f32::MAX));
    assert!(matches!(
        result,
        Err(CubeClGraphForwardError::Graph(
            CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::RmsMeanSquare,
                index: 0
            }
        ))
    ));
    Ok(())
}
