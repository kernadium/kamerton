//! Portable lanes keep every bit inline and on the worker pool; a planted order fails.

use super::*;
use crate::runner::{persistent_execution, portable_execution};
use kamerton_dtypes::BFloat16;
use rstest::rstest;
use std::sync::Arc;

/// Planted contraction-order change for positive controls: every output sums its terms in
/// descending order. It reports the portable mechanism, so a portable route admits it unchanged.
#[derive(Debug)]
pub(crate) struct DescendingContraction;

impl OutputLaneEvaluator for DescendingContraction {
    fn mechanism(&self) -> OutputLaneMechanism {
        OutputLaneMechanism::Portable
    }

    fn lanes(&self) -> usize {
        1
    }

    fn evaluate(
        &self,
        left: MatrixOperand<'_>,
        right: MatrixOperand<'_>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        match (left, right) {
            (MatrixOperand::Binary32(left), MatrixOperand::Binary32(right)) => {
                descending(left, right, bias, first_row, output)
            }
            (MatrixOperand::Binary32(left), MatrixOperand::BFloat16(right)) => {
                descending(left, right, bias, first_row, output)
            }
            (MatrixOperand::BFloat16(left), MatrixOperand::Binary32(right)) => {
                descending(left, right, bias, first_row, output)
            }
            (MatrixOperand::BFloat16(left), MatrixOperand::BFloat16(right)) => {
                descending(left, right, bias, first_row, output)
            }
        }
        Ok(())
    }
}

fn descending(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) {
    let output_columns = right.columns();
    let rows = output.row_count(output_columns);
    for local_row in 0..rows {
        let values = output.row_mut(local_row, output_columns);
        for (column, value) in values.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for term in (0..left.columns()).rev() {
                let product_left = left.load(first_row + local_row, term);
                sum = product_left.mul_add(right.load(term, column), sum);
            }
            *value = matrix_product::with_bias(sum, bias, column);
        }
    }
}

const ROWS: usize = 19;
const TERMS: usize = 37;
const COLUMNS: usize = 21;

fn product_bits<Element: MatrixElement>(
    left_storage: &[Element],
    right_storage: &[Element],
    bias: &[f32],
    execution: MatrixProductExecution,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    // Offset rows with padding, and right storage read through a transposed view.
    let left = MatrixView::new(
        left_storage,
        MatrixLayout {
            rows: ROWS,
            columns: TERMS,
            row_stride: TERMS + 1,
            column_stride: 1,
            offset: 1,
        },
    )?;
    let right = MatrixView::new(
        right_storage,
        MatrixLayout {
            rows: COLUMNS,
            columns: TERMS,
            row_stride: TERMS + 1,
            column_stride: 1,
            offset: 1,
        },
    )?
    .transpose();
    let values = matrix_product::<SCALAR_OUTPUT_LANES>(left, right, Some(bias), execution)?;
    Ok(values.iter().map(|value| value.to_bits()).collect())
}

/// Output bits of the inline and pooled compositions, and of the planted order.
struct ObservedBits {
    routes: Vec<Vec<u32>>,
    planted: Vec<u32>,
}

fn routes_and_planted_bits<Element: MatrixElement>(
    left_storage: &[Element],
    right_storage: &[Element],
    bias: &[f32],
) -> Result<ObservedBits, Box<dyn std::error::Error>> {
    // Three workers and a one-operation threshold split the 19 rows into three tile partitions.
    let executions = [
        portable_execution(1, crate::engine::MINIMUM_WORK_PER_WORKER)?,
        portable_execution(3, 1)?,
    ];
    let mut routes = Vec::new();
    for execution in executions {
        routes.push(product_bits(left_storage, right_storage, bias, execution)?);
    }
    let mut planted = persistent_execution(3, 1)?;
    planted.output_lanes = Some(Arc::new(DescendingContraction));
    let planted = product_bits(left_storage, right_storage, bias, planted)?;
    Ok(ObservedBits { routes, planted })
}

#[rstest]
#[case::binary32(false)]
#[case::bfloat16(true)]
fn should_keep_every_bit_when_portable_lanes_run_inline_or_pooled(
    #[case] bfloat16: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: varied operands whose sums round differently in another order, with row, lane and
    // contraction tails, a bias, and the inline and pooled compositions of the same lanes.
    let left: Vec<f32> = (0..ROWS * (TERMS + 1) + 1)
        .map(|index| ((index * 37 % 101) as f32 - 50.0) / 7.0)
        .collect();
    let right: Vec<f32> = (0..COLUMNS * (TERMS + 1) + 1)
        .map(|index| ((index * 53 % 97) as f32 - 48.0) / 11.0)
        .collect();
    let bias: Vec<f32> = (0..COLUMNS)
        .map(|column| (column as f32 - 10.0) / 32.0)
        .collect();
    // When: each composition evaluates the same product, and a planted descending order does too.
    let ObservedBits {
        routes: observed,
        planted,
    } = if bfloat16 {
        let narrow = |values: &[f32]| -> Vec<BFloat16> {
            values
                .iter()
                .map(|value| BFloat16::from_bits((value.to_bits() >> 16) as u16))
                .collect()
        };
        routes_and_planted_bits(&narrow(&left), &narrow(&right), &bias)?
    } else {
        routes_and_planted_bits(&left, &right, &bias)?
    };
    // Then: inline and pooled agree bit for bit; the same comparison catches the order change.
    assert_eq!(
        observed[0], observed[1],
        "inline portable versus portable pool"
    );
    assert_ne!(
        observed[0], planted,
        "a planted descending order must change bits"
    );
    Ok(())
}
