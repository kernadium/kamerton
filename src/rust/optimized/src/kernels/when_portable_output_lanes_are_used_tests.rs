//! Portable SIMD addressing and tails against an independent naive ascending-K oracle.

use super::*;
use crate::engine::EngineError;
use crate::runner::portable_execution;
use kamerton_dtypes::BFloat16;
use rstest::rstest;

fn observe<Left: MatrixElement, Right: MatrixElement>(
    left_storage: &[Left],
    right_storage: &[Right],
    rows: usize,
    columns: usize,
    terms: usize,
    transposed: bool,
) -> Result<(Vec<u32>, [Vec<u32>; 2]), EngineError> {
    let left = MatrixView::new(
        left_storage,
        MatrixLayout {
            rows,
            columns: terms,
            row_stride: terms + 1,
            column_stride: 1,
            offset: 1,
        },
    )?;
    let right = if transposed {
        MatrixView::new(
            right_storage,
            MatrixLayout {
                rows: columns,
                columns: terms,
                row_stride: terms + 1,
                column_stride: 1,
                offset: 1,
            },
        )?
        .transpose()
    } else {
        MatrixView::new(
            right_storage,
            MatrixLayout {
                rows: terms,
                columns,
                row_stride: columns + 1,
                column_stride: 1,
                offset: 1,
            },
        )?
    };
    let bias: Vec<_> = (0..columns)
        .map(|index| (index as f32 - 9.0) / 32.0)
        .collect();
    // Checking-only oracle does not call MatrixView::load, an engine traversal,
    // output_tile, or another producing engine. Address logical cells independently.
    let mut expected = Vec::new();
    for row in 0..rows {
        for (column, column_bias) in bias.iter().enumerate() {
            let mut sum = 0.0_f32;
            for term in 0..terms {
                let left_value = left_storage[1 + row * (terms + 1) + term].binary32();
                let right_index = if transposed {
                    1 + column * (terms + 1) + term
                } else {
                    1 + term * (columns + 1) + column
                };
                let right_value = right_storage[right_index].binary32();
                sum = if cfg!(target_arch = "wasm32") {
                    left_value * right_value + sum
                } else {
                    left_value.mul_add(right_value, sum)
                };
            }
            expected.push(sum + column_bias);
        }
    }
    let portable = portable_execution(2, 1)?;
    let mut actual_bits = [Vec::new(), Vec::new()];
    for bits in &mut actual_bits {
        let actual =
            matrix_product::<SCALAR_OUTPUT_LANES>(left, right, Some(&bias), portable.clone())?;
        *bits = actual.iter().map(|value| value.to_bits()).collect();
    }
    Ok((
        expected.iter().map(|value| value.to_bits()).collect(),
        actual_bits,
    ))
}

fn padded_values(rows: usize, columns: usize, row_factor: usize, column_factor: usize) -> Vec<f32> {
    let mut storage = vec![f32::NAN; 1 + rows * (columns + 1)];
    for row in 0..rows {
        for column in 0..columns {
            storage[1 + row * (columns + 1) + column] =
                ((row * row_factor + column * column_factor) % 37) as f32 / 13.0 - 1.0;
        }
    }
    storage
}

fn padded_bf16(values: &[f32]) -> Vec<BFloat16> {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                BFloat16::from_bits(0x7fc1)
            } else {
                BFloat16::from_bits(kamerton_dtypes::direct_round_binary64_to_bfloat16_bits(
                    f64::from(*value),
                ))
            }
        })
        .collect()
}

#[rstest]
#[case::batch_one_weight_block_tail(1, 17)]
#[case::rows7_columns15(7, 15)]
#[case::rows7_columns16(7, 16)]
#[case::rows7_columns17(7, 17)]
#[case::rows7_columns31(7, 31)]
#[case::rows7_columns32(7, 32)]
#[case::rows7_columns33(7, 33)]
#[case::rows8_columns15(8, 15)]
#[case::rows8_columns16(8, 16)]
#[case::rows8_columns17(8, 17)]
#[case::rows8_columns31(8, 31)]
#[case::rows8_columns32(8, 32)]
#[case::rows8_columns33(8, 33)]
#[case::rows9_columns15(9, 15)]
#[case::rows9_columns16(9, 16)]
#[case::rows9_columns17(9, 17)]
#[case::rows9_columns31(9, 31)]
#[case::rows9_columns32(9, 32)]
#[case::rows9_columns33(9, 33)]
#[case::rows15_columns15(15, 15)]
#[case::rows15_columns16(15, 16)]
#[case::rows15_columns17(15, 17)]
#[case::rows15_columns31(15, 31)]
#[case::rows15_columns32(15, 32)]
#[case::rows15_columns33(15, 33)]
#[case::rows16_columns15(16, 15)]
#[case::rows16_columns16(16, 16)]
#[case::rows16_columns17(16, 17)]
#[case::rows16_columns31(16, 31)]
#[case::rows16_columns32(16, 32)]
#[case::rows16_columns33(16, 33)]
#[case::rows17_columns15(17, 15)]
#[case::rows17_columns16(17, 16)]
#[case::rows17_columns17(17, 17)]
#[case::rows17_columns31(17, 31)]
#[case::rows17_columns32(17, 32)]
#[case::rows17_columns33(17, 33)]
#[case::rows31_columns15(31, 15)]
#[case::rows31_columns16(31, 16)]
#[case::rows31_columns17(31, 17)]
#[case::rows31_columns31(31, 31)]
#[case::rows31_columns32(31, 32)]
#[case::rows31_columns33(31, 33)]
fn should_match_declared_order_when_dtypes_strides_and_all_tails_are_executed(
    #[case] rows: usize,
    #[case] columns: usize,
) -> Result<(), EngineError> {
    // Given: individually named row/width cases, typed operands and NaN-poisoned padding.
    let terms = 19;
    let left = padded_values(rows, terms, 7, 13);
    let left_bits = padded_bf16(&left);
    let normal = padded_values(terms, columns, 11, 17);
    let transposed = padded_values(columns, terms, 11, 17);
    let inputs = [("normal", false, normal), ("transposed", true, transposed)];
    // When: actual selected lanes load only logical cells and execute full lanes and tails twice.
    let mut observations = Vec::new();
    for (layout_id, transposed, right) in inputs {
        let right_bits = padded_bf16(&right);
        for (dtype_id, observed) in [
            (
                "bf16_bf16",
                observe(&left_bits, &right_bits, rows, columns, terms, transposed)?,
            ),
            (
                "bf16_fp32",
                observe(&left_bits, &right, rows, columns, terms, transposed)?,
            ),
            (
                "fp32_bf16",
                observe(&left, &right_bits, rows, columns, terms, transposed)?,
            ),
            (
                "fp32_fp32",
                observe(&left, &right, rows, columns, terms, transposed)?,
            ),
        ] {
            observations.push((layout_id, dtype_id, observed));
        }
    }
    // Then: every output bit equals the independent oracle; poison never enters any output.
    for (layout_id, dtype_id, (expected, observed)) in observations {
        for (repeat, actual) in observed.into_iter().enumerate() {
            assert_eq!(actual, expected, "{layout_id}/{dtype_id}/repeat{repeat}");
        }
    }
    Ok(())
}

#[test]
fn should_add_bias_after_the_wide_contraction_when_simd_output_is_stored() -> Result<(), EngineError>
{
    // Given: cancellation followed by 257, whose early BF16 store loses the remainder.
    // Bias-first gives 257, bias-last gives 1; an early BF16 dot store gives 0.
    let left = [1.0e20, -1.0e20, 257.0];
    let right = [1.0; 3 * 17];
    let bias = [-256.0; 17];
    // When: the selected lanes compute all full output lanes and one tail lane.
    let result = matrix_product::<SCALAR_OUTPUT_LANES>(
        MatrixView::new(
            &left,
            MatrixLayout {
                rows: 1,
                columns: 3,
                row_stride: 3,
                column_stride: 1,
                offset: 0,
            },
        )?,
        MatrixView::new(
            &right,
            MatrixLayout {
                rows: 3,
                columns: 17,
                row_stride: 17,
                column_stride: 1,
                offset: 0,
            },
        )?,
        Some(&bias),
        portable_execution(2, 1)?,
    )?;
    // Then: bias precedes the result's sole f32 store and subsequent BF16 conversion.
    assert_eq!(result, vec![1.0; 17]);
    Ok(())
}

#[rstest]
#[case::fused(true)]
#[case::ascending(false)]
fn should_preserve_target_rounding_and_term_order_when_output_lanes_accumulate(
    #[case] fused: bool,
) -> Result<(), EngineError> {
    // Given: a fused-rounding witness or cancellation whose reassociation changes the result.
    let epsilon = f32::EPSILON;
    let (left, right, expected) = if fused {
        // (1+2^-23)*(1-2^-23)-1 = -2^-46, but split multiply/add gives zero.
        (
            [-1.0, 1.0 + epsilon, 0.0],
            [1.0, 1.0 - epsilon, 0.0],
            if cfg!(target_arch = "wasm32") {
                0.0
            } else {
                -(epsilon * epsilon)
            },
        )
    } else {
        // Ascending ((0+1e20)+3)-1e20 = 0; cancelling the extremes first gives 3.
        ([1.0e20, 3.0, -1.0e20], [1.0; 3], 0.0)
    };
    let strip: Vec<_> = right.into_iter().flat_map(|value| [value; 17]).collect();
    // When: full selected vectors and a tail execute the same increasing-K loop.
    let actual = matrix_product::<SCALAR_OUTPUT_LANES>(
        MatrixView::new(
            &left,
            MatrixLayout {
                rows: 1,
                columns: 3,
                row_stride: 3,
                column_stride: 1,
                offset: 0,
            },
        )?,
        MatrixView::new(
            &strip,
            MatrixLayout {
                rows: 3,
                columns: 17,
                row_stride: 17,
                column_stride: 1,
                offset: 0,
            },
        )?,
        None,
        portable_execution(2, 1)?,
    )?;
    // Then: every column, including the partial strip, has its target-specific rounding.
    assert!(
        actual
            .iter()
            .all(|value| value.to_bits() == expected.to_bits())
    );
    Ok(())
}

#[test]
fn should_discard_the_candidate_when_finite_simd_products_overflow() -> Result<(), EngineError> {
    // Given: finite admitted operands, with overflowing full-vector and tail products.
    let left_storage = [f32::MAX];
    let right_storage = [2.0; 17];
    let execution = portable_execution(2, 1)?;
    // When: actual selected-lane arithmetic, not input admission, produces nonfinite results.
    let result = matrix_product::<SCALAR_OUTPUT_LANES>(
        MatrixView::new(
            &left_storage,
            MatrixLayout {
                rows: 1,
                columns: 1,
                row_stride: 1,
                column_stride: 1,
                offset: 0,
            },
        )?,
        MatrixView::new(
            &right_storage,
            MatrixLayout {
                rows: 1,
                columns: 17,
                row_stride: 17,
                column_stride: 1,
                offset: 0,
            },
        )?,
        None,
        execution,
    );
    // Then: no partial result or alternate route is returned.
    assert_eq!(result, Err(KernelError::NonFinite));
    Ok(())
}

#[rstest]
#[case::binary32(false)]
#[case::bf16_widened(true)]
fn should_retain_subnormals_when_selected_full_and_tail_lanes_execute(
    #[case] bf16: bool,
) -> Result<(), EngineError> {
    // Given: exact subnormal operands, with sixteen output columns and a seventeenth tail.
    let binary32 = [f32::from_bits(1)];
    let bfloat16 = [BFloat16::from_bits(1)];
    let right = [1.0; 17];
    let left_layout = MatrixLayout {
        rows: 1,
        columns: 1,
        row_stride: 1,
        column_stride: 1,
        offset: 0,
    };
    let right = MatrixView::new(
        &right,
        MatrixLayout {
            rows: 1,
            columns: 17,
            row_stride: 17,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let execution = portable_execution(2, 1)?;
    // When: the real runtime-selected portable adapter loads and widens the selected dtype.
    let actual = if bf16 {
        matrix_product::<SCALAR_OUTPUT_LANES>(
            MatrixView::new(&bfloat16, left_layout)?,
            right,
            None,
            execution,
        )?
    } else {
        matrix_product::<SCALAR_OUTPUT_LANES>(
            MatrixView::new(&binary32, left_layout)?,
            right,
            None,
            execution,
        )?
    };
    // Then: the observed host retains subnormal bits without an owned MXCSR write.
    let expected_bits = if bf16 { 0x0001_0000 } else { 1 };
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        vec![expected_bits; 17]
    );
    Ok(())
}
