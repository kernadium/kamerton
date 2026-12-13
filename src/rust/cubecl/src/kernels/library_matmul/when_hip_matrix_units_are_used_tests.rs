//! HIP library projections: both operand orientations of the graph's three multiplies, and the
//! repository-recorded gfx1151 matrix-unit cancellation witness.
//!
//! These cases select the intended library strategies. Actual GPU execution and retained emitted
//! code identities are still required to attest the actual instructions.

use std::error::Error;

use cubecl::hip::AmdDevice;
use half::bf16;

use super::*;
use crate::CubeClGraphStage;
use crate::graph_support::{empty_tensor, upload_tensor};

/// Which of the graph's three multiplies a case reproduces, by operand orientation.
#[derive(Clone, Copy, Debug)]
enum GraphMultiply {
    /// result[batch, output] = input x weight^T: stored left, transposed right.
    Forward,
    /// input_gradient = result_gradient x weight: both stored.
    InputGradient,
    /// weight_gradient = result_gradient^T x input: transposed left, stored right.
    WeightGradient,
}

#[rstest::rstest]
#[case::bf16_forward(true, GraphMultiply::Forward)]
#[case::bf16_input_gradient(true, GraphMultiply::InputGradient)]
#[case::bf16_weight_gradient(true, GraphMultiply::WeightGradient)]
#[case::fp32_forward(false, GraphMultiply::Forward)]
#[case::fp32_input_gradient(false, GraphMultiply::InputGradient)]
#[case::fp32_weight_gradient(false, GraphMultiply::WeightGradient)]
fn should_multiply_small_integers_exactly_in_each_orientation_when_hip_projections_run(
    #[case] bfloat16: bool,
    #[case] multiply_kind: GraphMultiply,
) -> Result<(), Box<dyn Error>> {
    // Given: 24 x 40 by 40 x 32 operands of small positive integers, exact in BF16 and with
    // exact FP32 sums in any order, stored in the orientation this graph multiply reads.
    let client = cubecl::Device::Hip(AmdDevice::default()).client();
    let (rows, shared_dimension, columns) = (24_usize, 40_usize, 32_usize);
    let left = |row: usize, index: usize| ((row * 7 + index * 3) % 3 + 1) as f32;
    let right = |index: usize, column: usize| ((index * 5 + column) % 3 + 1) as f32;
    let (left_transposed, right_transposed) = match multiply_kind {
        GraphMultiply::Forward => (false, true),
        GraphMultiply::InputGradient => (false, false),
        GraphMultiply::WeightGradient => (true, false),
    };
    let left_tensor = stored(
        &client,
        bfloat16,
        rows,
        shared_dimension,
        left_transposed,
        &left,
    )?;
    let right_tensor = stored(
        &client,
        bfloat16,
        shared_dimension,
        columns,
        right_transposed,
        &right,
    )?;
    let result = empty_tensor(
        &client,
        CubeClGraphStage::OutputProjection,
        &[rows, columns],
    )?;
    let operand = |tensor, transposed| {
        if transposed {
            MatrixOperand::Transposed(tensor)
        } else {
            MatrixOperand::Stored(tensor)
        }
    };

    // When: the library multiplies them with the pinned strategy for the storage type.
    let strategy = multiply(
        &client,
        operand(&left_tensor, left_transposed),
        operand(&right_tensor, right_transposed),
        &result,
    )?;

    // Then: BF16 selects the MMA strategy, FP32 register tiles, and every sum is exact.
    // Selecting that strategy is not by itself emitted-instruction attestation.
    let expected_strategy = if bfloat16 {
        PinnedStrategy::MatrixUnits
    } else {
        PinnedStrategy::RegisterTiles
    };
    assert_eq!(strategy, expected_strategy);
    let observed = f32::from_bytes(&client.read_one(result.handle.clone())?).to_vec();
    for row in 0..rows {
        for column in 0..columns {
            let sum = (0..shared_dimension)
                .map(|index| left(row, index) * right(index, column))
                .sum::<f32>();
            assert_eq!(
                observed[row * columns + column],
                sum,
                "{multiply_kind:?} {row},{column}"
            );
        }
    }
    Ok(())
}

#[test]
fn should_reproduce_the_recorded_gfx1151_cancellation_when_hip_matrix_units_sum_opposites()
-> Result<(), Box<dyn Error>> {
    // Given: the repository-recorded cross-entropy head operands: each left row holds
    // -0.125 and +0.125, and the right [2, 2] view (row stride 8) picks both with weight 1.
    let client = cubecl::Device::Hip(AmdDevice::default()).client();
    let left_words: [u16; 8] = [
        0xbe00, 0x3e00, 0xbe00, 0x3e00, 0xbe00, 0x3e00, 0x3e00, 0xbe00,
    ];
    let mut right_words = [0_u16; 16];
    (right_words[0], right_words[8]) = (0x3f80, 0x3f80);
    let left = TensorHandle::new_contiguous(
        vec![4, 2],
        client.create_from_slice(u16::as_bytes(&left_words)),
        u16::elem_type_native(),
    );
    let right = TensorHandle::new(
        client.create_from_slice(u16::as_bytes(&right_words)),
        vec![2, 2],
        vec![8, 1],
        u16::elem_type_native(),
    );
    let result = empty_tensor(&client, CubeClGraphStage::OutputProjection, &[4, 2])?;

    // When: the matrix units sum each row's two opposite products in FP32.
    let strategy = multiply(
        &client,
        MatrixOperand::Stored(&left),
        MatrixOperand::Stored(&right),
        &result,
    )?;

    // Then: exact cancellation is zero everywhere. On gfx1151 this matrix-unit route
    // instead returns -2^-27 in the first column: a target-specific observation,
    // not a generic scalar arithmetic identity.
    assert_eq!(strategy, PinnedStrategy::MatrixUnits);
    let words = f32::from_bytes(&client.read_one(result.handle.clone())?)
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let fingerprint = &client.properties().identity.fingerprint;
    eprintln!("CUBECL_MMA_CANCELLATION target={fingerprint} words={words:08x?}");
    let expected = match kamerton_contracts::v1::observed_target_suffix(fingerprint, "hip-kernel_")
    {
        Some("gfx1151") => [
            0xb200_0000,
            0,
            0xb200_0000,
            0,
            0xb200_0000,
            0,
            0xb200_0000,
            0,
        ],
        _ => [0; 8],
    };
    assert_eq!(words, expected);
    Ok(())
}

/// Uploads `value(row, column)` for a `[rows, columns]` matrix in the graph's storage (BF16
/// encodings or FP32), stored transposed (`[columns, rows]`) when the multiply reads a transpose.
fn stored(
    client: &Client,
    bfloat16: bool,
    rows: usize,
    columns: usize,
    transposed: bool,
    value: &dyn Fn(usize, usize) -> f32,
) -> Result<TensorHandle, Box<dyn Error>> {
    let (outer, inner) = if transposed {
        (columns, rows)
    } else {
        (rows, columns)
    };
    let values = (0..outer * inner)
        .map(|offset| {
            let (first, second) = (offset / inner, offset % inner);
            if transposed {
                value(second, first)
            } else {
                value(first, second)
            }
        })
        .collect::<Vec<_>>();
    if !bfloat16 {
        return Ok(upload_tensor(client, &[outer, inner], &values)?);
    }
    let words = values
        .iter()
        .map(|value| bf16::from_f32(*value).to_bits())
        .collect::<Vec<_>>();
    Ok(TensorHandle::new_contiguous(
        vec![outer, inner],
        client.create_from_slice(u16::as_bytes(&words)),
        u16::elem_type_native(),
    ))
}
