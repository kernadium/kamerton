//! Real fixed-tree launches retain offset ownership, tail bounds and deterministic row stores.

use std::error::Error;

use super::*;
use crate::graph_support::{read_checked, upload_tensor};

#[test]
fn should_reduce_offset_rows_and_tails_on_cpu() -> Result<(), Box<dyn Error>> {
    // Given: CPU client and offset loss row reduction cases.
    // When: reducing offset rows and tails on CPU.
    // Then: deterministic row stores match expected loss sums.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    require_offset_rows_and_tails(&client)
}

#[cfg(feature = "hip")]
#[test]
fn should_reduce_offset_rows_and_tails_on_hip() -> Result<(), Box<dyn Error>> {
    // Given: HIP client and offset loss row reduction cases.
    // When: reducing offset rows and tails on HIP.
    // Then: deterministic row stores match expected loss sums.
    let client = cubecl::Device::Hip(cubecl::hip::AmdDevice::default()).client();
    require_offset_rows_and_tails(&client)
}

fn require_offset_rows_and_tails(client: &Client) -> Result<(), Box<dyn Error>> {
    // Given: constant and nonuniform dyadic rows, including vectorized and scalar tails.
    for width in [1, 36, 37, 512, 513] {
        let constants = [-2.0_f32, 0.0, 3.5];
        let constant_values: Vec<_> = constants
            .iter()
            .flat_map(|value| std::iter::repeat_n(*value, width))
            .collect();
        require_row_case(
            client,
            width,
            &constant_values,
            RowExpectations {
                sums: constants.map(|value| value * width as f32),
                maximums: constants,
                means: constants,
            },
        )?;
        let mut nonuniform_values = Vec::new();
        nonuniform_values.extend((1..=width).map(|column| column as f32));
        nonuniform_values.extend((1..=width).map(|column| -0.5 * column as f32));
        nonuniform_values.extend((0..width).map(|column| 3.0 + 0.25 * column as f32));
        // Independent arithmetic-series identities; every intermediate is exactly representable.
        let width_value = width as f32;
        let integer_sum = width_value * (width_value + 1.0) / 2.0;
        require_row_case(
            client,
            width,
            &nonuniform_values,
            RowExpectations {
                sums: [
                    integer_sum,
                    -0.5 * integer_sum,
                    3.0 * width_value + width_value * (width_value - 1.0) / 8.0,
                ],
                maximums: [width_value, -0.5, 3.0 + (width_value - 1.0) / 4.0],
                means: [
                    (width_value + 1.0) / 2.0,
                    -(width_value + 1.0) / 4.0,
                    3.0 + (width_value - 1.0) / 8.0,
                ],
            },
        )?;
    }
    Ok(())
}

struct RowExpectations {
    sums: [f32; 3],
    maximums: [f32; 3],
    means: [f32; 3],
}

fn require_row_case(
    client: &Client,
    width: usize,
    values: &[f32],
    expected: RowExpectations,
) -> Result<(), Box<dyn Error>> {
    let mut input_values = vec![f32::NAN];
    input_values.extend_from_slice(values);
    input_values.push(f32::NAN);
    let input_owner = upload_tensor(client, &[input_values.len()], &input_values)?;
    let input = interior(&input_owner, values.len());

    // When: each operation runs twice into offset destinations on the actual selected client.
    for _ in 0..2 {
        let sum_owner = upload_tensor(client, &[5], &[-99.0; 5])?;
        let max_owner = upload_tensor(client, &[5], &[-99.0; 5])?;
        let mean_owner = upload_tensor(client, &[5], &[-99.0; 5])?;
        let sums = interior(&sum_owner, 3);
        let maximums = interior(&max_owner, 3);
        let means = interior(&mean_owner, 3);
        let shape = [3, width];
        let stage = CubeClGraphStage::MeanSquaredErrorLoss;
        sum_rows(client, stage, shape, &input, &sums)?;
        maximum_rows(client, stage, shape, &input, &maximums)?;
        let _mean_sums = mean_rows(
            client,
            stage,
            shape,
            &input,
            &means,
            "loss reduction test flush",
        )?;

        // Then: exact row values, repeatability and both owner sentinels survive; poison is unread.
        require_output(client, stage, sum_owner, expected.sums)?;
        require_output(client, stage, max_owner, expected.maximums)?;
        require_output(client, stage, mean_owner, expected.means)?;
    }
    Ok(())
}

fn interior(owner: &TensorHandle, count: usize) -> TensorHandle {
    let handle = owner
        .handle
        .clone()
        .offset_start(size_of::<f32>() as u64)
        .offset_end(size_of::<f32>() as u64);
    TensorHandle::new_contiguous(vec![count], handle, owner.dtype)
}

fn require_output(
    client: &Client,
    stage: CubeClGraphStage,
    owner: TensorHandle,
    expected: [f32; 3],
) -> Result<(), Box<dyn Error>> {
    let actual = read_checked(client, owner, stage, 5)?;
    let expected = [-99.0, expected[0], expected[1], expected[2], -99.0];
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected.map(f32::to_bits),
    );
    Ok(())
}
