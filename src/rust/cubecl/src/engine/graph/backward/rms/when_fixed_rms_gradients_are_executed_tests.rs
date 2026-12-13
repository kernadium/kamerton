//! Actual graph row-projection and column-scale sums with exact signed FP32/BF16 fixtures.

use std::error::Error;

use super::*;
use crate::CubeClGraphError;
use crate::engine::graph_storage_assertions::{
    read_values, require_bits, run_fixed_rms_matrix, stored_value,
};
use crate::graph_support::{PassStatus, upload_tensor};

#[test]
fn should_preserve_exact_graph_gradient_axes_and_stores_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: CPU client and graph gradient test cases.
    // When: evaluating graph gradient axes and stores on CPU.
    // Then: exact gradient projections match reference stores.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_graph_gradients(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_exact_graph_gradient_axes_and_stores_on_hip() -> Result<(), Box<dyn Error>> {
    // Given: HIP client and graph gradient test cases.
    // When: evaluating graph gradient axes and stores on HIP.
    // Then: exact gradient projections match reference stores.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_graph_gradients(&client)
}

fn require_graph_gradients(client: &Client) -> Result<(), Box<dyn Error>> {
    run_fixed_rms_matrix(
        client,
        require_gradient_case,
        require_projection_failure_priority,
    )
}

fn require_gradient_case(
    client: &Client,
    storage: GraphStorageDataType,
    batch: usize,
    width: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: all products are exact small dyadics; both signed axes vary independently.
    let shape = TensorShape::new(&[batch as u64, width as u64])?;
    let residual: Vec<_> = (0..batch * width)
        .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let gradient: Vec<_> = (0..batch * width)
        .map(|index| ((index % 5) as f32 - 2.0) * 0.25)
        .collect();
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
    let (expected_residual, expected_scale) =
        expected_gradient_axes(storage, batch, width, &residual, &gradient, &scales);
    let residual_tensor = stored(client, storage, shape.clone(), &[batch, width], &residual)?;
    let gradient_tensor = stored(client, storage, shape, &[batch, width], &gradient)?;
    let scale_tensor = stored(
        client,
        storage,
        TensorShape::new(&[width as u64])?,
        &[width],
        &scales,
    )?;
    let inverse = ResidentTensor::binary32(
        TensorShape::new(&[batch as u64])?,
        upload_tensor(client, &[batch], &vec![0.5; batch])?,
    );
    for _ in 0..2 {
        // When: the actual graph reverse executes both reductions and its single gradient stores.
        let result = reverse(
            client,
            &residual_tensor,
            &scale_tensor,
            &gradient_tensor,
            &inverse,
        )?;
        // Then: independent exact row projections/column sums determine every published word.
        assert_eq!(result.residual_stream.storage_data_type(), storage);
        assert_eq!(
            result.normalization_scale.storage_data_type(),
            GraphStorageDataType::Binary32
        );
        require_bits(
            &read_values(client, &result.residual_stream)?,
            &expected_residual,
        );
        require_bits(
            &read_values(client, &result.normalization_scale)?,
            &expected_scale,
        );
        require_bits(&read_values(client, &residual_tensor)?, &residual);
        require_bits(&read_values(client, &gradient_tensor)?, &gradient);
    }
    Ok(())
}

/// Independent host oracle: exact row projections and ascending column sums, before device work.
fn expected_gradient_axes(
    storage: GraphStorageDataType,
    batch: usize,
    width: usize,
    residual: &[f32],
    gradient: &[f32],
    scales: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let compute_scales: Vec<_> = scales
        .iter()
        .map(|value| stored_value(storage, *value))
        .collect();
    let projection: Vec<_> = (0..batch)
        .map(|row| {
            (0..width)
                .map(|column| {
                    let index = row * width + column;
                    (gradient[index] * compute_scales[column]) * residual[index]
                })
                .sum::<f32>()
                / width as f32
        })
        .collect();
    let expected_residual: Vec<_> = (0..batch * width)
        .map(|index| {
            let direct = (gradient[index] * compute_scales[index % width]) * 0.5;
            let correction = (residual[index] * 0.125) * projection[index / width];
            stored_value(storage, direct - correction)
        })
        .collect();
    let expected_scale: Vec<_> = (0..width)
        .map(|column| {
            (0..batch)
                .map(|row| {
                    let index = row * width + column;
                    (gradient[index] * residual[index]) * 0.5
                })
                .sum::<f32>()
        })
        .collect();
    (expected_residual, expected_scale)
}

fn require_projection_failure_priority(
    client: &Client,
    storage: GraphStorageDataType,
) -> Result<(), Box<dyn Error>> {
    // Given: the projection itself exceeds fp32, before inverse-cube/result/scale checks.
    let shape = TensorShape::new(&[1, 2])?;
    let residual = stored(client, storage, shape.clone(), &[1, 2], &[1.0; 2])?;
    let gradient = stored(
        client,
        storage,
        shape,
        &[1, 2],
        &[f32::from_bits(0x7F7F_0000); 2],
    )?;
    let scale = stored(client, storage, TensorShape::new(&[2])?, &[2], &[2.0; 2])?;
    let inverse = ResidentTensor::binary32(
        TensorShape::new(&[1])?,
        upload_tensor(client, &[1], &[0.5])?,
    );
    let result = reverse(client, &residual, &scale, &gradient, &inverse);
    assert!(matches!(
        result,
        Err(CubeClGraphBackwardError::Graph(
            CubeClGraphError::NonFiniteMaterialized {
                stage: CubeClGraphStage::RmsNormalizedGradientProjection,
                index: 0
            }
        ))
    ));
    Ok(())
}

fn stored(
    client: &Client,
    storage: GraphStorageDataType,
    shape: TensorShape,
    dimensions: &[usize],
    values: &[f32],
) -> Result<ResidentTensor, Box<dyn Error>> {
    Ok(ResidentTensor::new(
        shape,
        storage.upload(client, dimensions, values, CubeClGraphStage::RmsNormalized)?,
        storage,
    ))
}

/// Runs the reverse as one pass and reads its status checks, as the graph backward does.
fn reverse(
    client: &Client,
    residual_stream: &ResidentTensor,
    normalization_scale: &ResidentTensor,
    result_gradient: &ResidentTensor,
    inverse_root_mean_square: &ResidentTensor,
) -> Result<RmsGradients, CubeClGraphBackwardError> {
    let status = PassStatus::default();
    let gradients = backward(
        client,
        &status,
        residual_stream,
        normalization_scale,
        result_gradient,
        inverse_root_mean_square,
    );
    status.finish(client)?;
    gradients
}
