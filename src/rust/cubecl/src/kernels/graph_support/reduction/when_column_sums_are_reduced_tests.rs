//! Column-axis reductions retain offset handles and independently known signed sums.

use std::error::Error;

use super::*;
use crate::graph_support::{read_checked, upload_tensor};

#[test]
fn should_sum_offset_columns_with_nonuniform_signed_terms_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: CPU client and non-uniform signed column terms.
    // When: summing offset columns on CPU.
    // Then: exact column sums match reference calculations.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_column_sums(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_sum_offset_columns_with_nonuniform_signed_terms_on_hip() -> Result<(), Box<dyn Error>> {
    // Given: HIP client and non-uniform signed column terms.
    // When: summing offset columns on HIP.
    // Then: exact column sums match reference calculations.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_column_sums(&client)
}

fn require_column_sums(client: &Client) -> Result<(), Box<dyn Error>> {
    for [batch, width] in [[1, 1], [3, 36], [3, 37], [17, 512], [17, 513]] {
        // Given: independently varying signed dyadic columns and poison outside an offset view.
        let coefficients: Vec<_> = (0..width)
            .map(|column| {
                let magnitude = (column + 1) as f32;
                if column % 2 == 0 {
                    magnitude * 0.25
                } else {
                    -magnitude * 0.5
                }
            })
            .collect();
        let mut values = vec![f32::NAN];
        for row in 1..=batch {
            values.extend(coefficients.iter().map(|value| row as f32 * value));
        }
        values.push(f32::NAN);
        let input_owner = upload_tensor(client, &[values.len()], &values)?;
        let input = interior(&input_owner, vec![batch, width]);
        let row_sum = (batch * (batch + 1) / 2) as f32;
        let mut expected = vec![-99.0];
        expected.extend(coefficients.iter().map(|value| row_sum * value));
        expected.push(-99.0);
        for _ in 0..2 {
            // When: the real shared owner reduces the batch axis, including perpendicular vectors.
            let owner = upload_tensor(client, &[width + 2], &vec![-99.0; width + 2])?;
            let output = interior(&owner, vec![width]);
            let stage = CubeClGraphStage::RmsNormalizationScaleGradient;
            sum_columns(client, stage, [batch, width], &input, &output)?;
            flush(client, "column reduction test flush")?;
            let actual = read_checked(client, owner, stage, width + 2)?;
            // Then: every exact arithmetic-series sum and both owner sentinels survive repeatedly.
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

fn interior(owner: &TensorHandle, shape: Vec<usize>) -> TensorHandle {
    let handle = owner
        .handle
        .clone()
        .offset_start(size_of::<f32>() as u64)
        .offset_end(size_of::<f32>() as u64);
    TensorHandle::new_contiguous(shape, handle, owner.dtype)
}
