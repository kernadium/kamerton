//! Row, column, and 2D tile partition coverage and bitwise matrix-product equivalence.

use crate::kernels::{
    KernelError, MatrixElement, MatrixLayout, MatrixProductExecution, MatrixView,
    OutputLaneEvaluator, OutputTilePlan, OutputTileSplitKind, OutputTileValues, PartitionExecutor,
    SCALAR_OUTPUT_LANES, ScopedPartitionJob, matrix_product,
};
use rstest::rstest;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct CountingExecutor {
    workers: usize,
    dispatched_jobs: AtomicUsize,
}

impl PartitionExecutor for CountingExecutor {
    fn workers(&self) -> usize {
        self.workers
    }

    fn execute(&self, jobs: Vec<ScopedPartitionJob<'_>>) -> Result<(), KernelError> {
        self.dispatched_jobs.fetch_add(jobs.len(), Ordering::SeqCst);
        std::thread::scope(|scope| {
            for job in jobs {
                scope.spawn(job);
            }
        });
        Ok(())
    }
}

#[derive(Debug)]
struct RefuseTileScheduling;

impl PartitionExecutor for RefuseTileScheduling {
    fn workers(&self) -> usize {
        2
    }

    fn execute(&self, _jobs: Vec<ScopedPartitionJob<'_>>) -> Result<(), KernelError> {
        Err(KernelError::InvalidExecution)
    }
}

#[test]
fn should_return_worker_failure_when_an_inline_tile_executor_job_unwinds() -> Result<(), KernelError>
{
    // Given: a single-tile plan paired with an explicit executor and an unwinding tile body.
    let plan = OutputTilePlan::new(OutputTileValues {
        rows: 1,
        columns: 1,
        workers: 2,
        total_work: 1,
        minimum_work: 100,
        row_alignment: 8,
        column_alignment: 16,
    })?;
    let mut output = [0_usize; 1];
    // When: the single tile runs inline under CatchAsWorkerFailure and unwinds.
    let result = plan.try_for_each_with_executor(
        &mut output,
        Ok,
        |_, _, _| std::panic::resume_unwind(Box::new("planted tile failure")),
        Some(&RefuseTileScheduling),
    );
    // Then: inline unwinds map to KernelError::WorkerFailure without invoking the executor.
    assert_eq!(result, Err(KernelError::WorkerFailure));
    Ok(())
}

#[rstest]
#[case::single_worker_rows(32, 273, 1, 1, Rows)]
#[case::two_workers_columns(1, 273, 2, 2, Columns)]
#[case::two_workers_rows(16, 273, 2, 2, Rows)]
#[case::four_workers_columns(1, 273, 4, 4, Columns)]
#[case::four_workers_2d(12, 256, 4, 4, TwoDimensional)]
#[case::four_workers_rows(32, 273, 4, 4, Rows)]
#[case::sixteen_workers_batch1(1, 2048, 16, 16, Columns)]
#[case::sixteen_workers_batch1_odd_width(1, 273, 16, 16, Columns)]
#[case::sixteen_workers_batch1_width384(1, 384, 16, 16, Columns)]
#[case::sixteen_workers_batch3(3, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch4_narrow(4, 170, 16, 16, Columns)]
#[case::sixteen_workers_batch9(9, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch16_narrow16(16, 16, 16, 16, Rows)]
#[case::sixteen_workers_batch16_narrow32(16, 32, 16, 16, Rows)]
#[case::sixteen_workers_batch16_narrow64(16, 64, 16, 16, Rows)]
#[case::sixteen_workers_batch16_width170(16, 170, 16, 16, Rows)]
#[case::sixteen_workers_batch16_odd273(16, 273, 16, 16, Rows)]
#[case::sixteen_workers_batch16(16, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch32(32, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch49_width170(49, 170, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch64(64, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch96_narrow64(96, 64, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch96(96, 2048, 16, 16, TwoDimensional)]
#[case::sixteen_workers_batch128(128, 2048, 16, 16, Rows)]
fn should_saturate_all_workers_across_row_column_and_2d_tile_plans(
    #[case] rows: usize,
    #[case] columns: usize,
    #[case] workers: usize,
    #[case] expected_partitions: usize,
    #[case] expected_kind: OutputTileSplitKind,
) -> Result<(), KernelError> {
    // Given: small, mid-size, narrow-column, odd-width, and large batches across 1, 2, 4, 16 workers.
    let plan = OutputTilePlan::new(OutputTileValues {
        rows,
        columns,
        workers,
        total_work: rows * columns * 768,
        minimum_work: 1,
        row_alignment: 8,
        column_alignment: 16,
    })?;
    let mut output = vec![usize::MAX; rows * columns];
    // When: every disjoint tile writes each element's unique linear index.
    plan.try_for_each_with_executor(
        &mut output,
        Ok,
        |tile, _, buffer| {
            for local_row in 0..tile.row_count {
                let row = tile.first_row + local_row;
                let row_slice = buffer.row_mut(local_row, tile.column_count);
                for (offset, slot) in row_slice.iter_mut().enumerate() {
                    *slot = row * columns + tile.first_column + offset;
                }
            }
        },
        None,
    )?;
    // Then: the expected plan kind and worker count execute and cover every element once.
    assert_eq!(plan.split_kind(), expected_kind);
    assert_eq!(plan.partition_count(), expected_partitions);
    assert_eq!(output, (0..rows * columns).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn should_rank_tile_balance_above_row_alignment_when_splitting_49x170_across_sixteen_workers()
-> Result<(), KernelError> {
    // Given: a 49x170 output where aligned 16/16/16/1 rows leave four workers with 1 row.
    let plan = OutputTilePlan::new(OutputTileValues {
        rows: 49,
        columns: 170,
        workers: 16,
        total_work: 49 * 170 * 768,
        minimum_work: 1,
        row_alignment: 8,
        column_alignment: 16,
    })?;
    let mut output = vec![0_usize; 49 * 170];
    let max_tile_rows = AtomicUsize::new(0);
    let min_tile_rows = AtomicUsize::new(usize::MAX);
    // When: every tile records its row span while writing each element once.
    plan.try_for_each_with_executor(
        &mut output,
        Ok,
        |tile, _, buffer| {
            max_tile_rows.fetch_max(tile.row_count, Ordering::SeqCst);
            min_tile_rows.fetch_min(tile.row_count, Ordering::SeqCst);
            for local_row in 0..tile.row_count {
                let row = tile.first_row + local_row;
                for (offset, slot) in buffer
                    .row_mut(local_row, tile.column_count)
                    .iter_mut()
                    .enumerate()
                {
                    *slot = row * 170 + tile.first_column + offset;
                }
            }
        },
        None,
    )?;
    // Then: balance-first scoring picks 13-row maximum blocks instead of aligned 16/16/16/1.
    assert_eq!(plan.split_kind(), TwoDimensional);
    assert_eq!(plan.partition_count(), 16);
    assert_eq!(max_tile_rows.load(Ordering::SeqCst), 13);
    assert_eq!(min_tile_rows.load(Ordering::SeqCst), 10);
    assert_eq!(output, (0..49 * 170).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn should_saturate_sixteen_workers_and_cover_every_element_when_batch_ranges_from_1_to_128()
-> Result<(), KernelError> {
    // Given: every batch size in 1..=128 at width 2048 and 16 workers.
    for rows in 1..=128 {
        let plan = OutputTilePlan::new(OutputTileValues {
            rows,
            columns: 2048,
            workers: 16,
            total_work: rows * 2048 * 768,
            minimum_work: 1,
            row_alignment: 8,
            column_alignment: 16,
        })?;
        let mut coverage = vec![0_u8; rows * 2048];
        // When: all tiles execute across the output buffer.
        plan.try_for_each_with_executor(
            &mut coverage,
            Ok,
            |tile, _, buffer| {
                for local_row in 0..tile.row_count {
                    for slot in buffer.row_mut(local_row, tile.column_count) {
                        *slot += 1;
                    }
                }
            },
            None,
        )?;
        // Then: all 16 workers participate and every element is written exactly once.
        assert_eq!(plan.partition_count(), 16, "rows={rows}");
        assert!(coverage.iter().all(|&hits| hits == 1), "rows={rows}");
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TileProductGeometry {
    rows: usize,
    terms: usize,
    columns: usize,
    orientation: TestRightOrientation,
}

#[derive(Clone, Copy)]
enum TestOperandKind {
    Binary32,
    BFloat16,
}

#[derive(Clone, Copy)]
enum TestRightOrientation {
    Normal,
    Transposed,
}

fn evaluate_tiled_product<Element: MatrixElement>(
    left: &[Element],
    right: &[Element],
    geometry: TileProductGeometry,
    bias: &[f32],
    execution: MatrixProductExecution,
) -> Result<Vec<f32>, KernelError> {
    let left_view = MatrixView::new(
        left,
        MatrixLayout {
            rows: geometry.rows,
            columns: geometry.terms,
            row_stride: geometry.terms,
            column_stride: 1,
            offset: 0,
        },
    )?;
    let right_view = match geometry.orientation {
        Transposed => MatrixView::new(
            right,
            MatrixLayout {
                rows: geometry.columns,
                columns: geometry.terms,
                row_stride: geometry.terms,
                column_stride: 1,
                offset: 0,
            },
        )?
        .transpose(),
        Normal => MatrixView::new(
            right,
            MatrixLayout {
                rows: geometry.terms,
                columns: geometry.columns,
                row_stride: geometry.columns,
                column_stride: 1,
                offset: 0,
            },
        )?,
    };
    matrix_product::<SCALAR_OUTPUT_LANES>(left_view, right_view, Some(bias), execution)
}

fn evaluate_operand_pair(
    geometry: TileProductGeometry,
    operand_kind: TestOperandKind,
    serial_execution: MatrixProductExecution,
    parallel_execution: MatrixProductExecution,
) -> Result<(Vec<f32>, Vec<f32>), KernelError> {
    let left_binary32: Vec<f32> = (0..geometry.rows * geometry.terms)
        .map(|index| ((index * 19 % 71) as f32 - 35.0) / 17.0)
        .collect();
    let right_binary32: Vec<f32> = (0..geometry.terms * geometry.columns)
        .map(|index| ((index * 13 % 53) as f32 - 26.0) / 19.0)
        .collect();
    let bias: Vec<f32> = (0..geometry.columns)
        .map(|index| (index as f32 - 100.0) / 64.0)
        .collect();
    match operand_kind {
        BFloat16 => {
            let round = |values: &[f32]| -> Vec<kamerton_dtypes::BFloat16> {
                values
                    .iter()
                    .map(|value| {
                        kamerton_dtypes::BFloat16::from_bits(
                            kamerton_dtypes::direct_round_binary64_to_bfloat16_bits(f64::from(
                                *value,
                            )),
                        )
                    })
                    .collect()
            };
            let left_bfloat16 = round(&left_binary32);
            let right_bfloat16 = round(&right_binary32);
            Ok((
                evaluate_tiled_product(
                    &left_bfloat16,
                    &right_bfloat16,
                    geometry,
                    &bias,
                    serial_execution,
                )?,
                evaluate_tiled_product(
                    &left_bfloat16,
                    &right_bfloat16,
                    geometry,
                    &bias,
                    parallel_execution,
                )?,
            ))
        }
        Binary32 => Ok((
            evaluate_tiled_product(
                &left_binary32,
                &right_binary32,
                geometry,
                &bias,
                serial_execution,
            )?,
            evaluate_tiled_product(
                &left_binary32,
                &right_binary32,
                geometry,
                &bias,
                parallel_execution,
            )?,
        )),
    }
}

use OutputTileSplitKind::{Columns, Rows, TwoDimensional};
use TestOperandKind::{BFloat16, Binary32};
use TestRightOrientation::{Normal, Transposed};

#[rstest]
#[case::w1_rows(32, 17, 1, 1, Rows, Binary32, Normal)]
#[case::w2_columns_bf16(1, 17, 1, 2, Columns, BFloat16, Transposed)]
#[case::w4_2d_bf16(12, 16, 0, 4, TwoDimensional, BFloat16, Normal)]
#[case::w4_rows_fp32(32, 17, 1, 4, Rows, Binary32, Transposed)]
#[case::w16_columns_batch1_odd(1, 17, 1, 16, Columns, BFloat16, Transposed)]
#[case::w16_columns_narrow(4, 10, 1, 16, Columns, BFloat16, Normal)]
#[case::w16_rows_batch16_narrow(16, 4, 0, 16, Rows, Binary32, Normal)]
#[case::w16_2d_batch16(16, 16, 0, 16, TwoDimensional, Binary32, Transposed)]
#[case::w16_2d_batch32(32, 16, 0, 16, TwoDimensional, BFloat16, Normal)]
#[case::w16_2d_batch64(64, 16, 0, 16, TwoDimensional, BFloat16, Transposed)]
#[case::w16_rows_batch128(128, 10, 1, 16, Rows, Binary32, Normal)]
fn should_match_serial_bits_across_row_column_and_2d_plans_at_all_worker_counts(
    #[case] rows: usize,
    #[case] column_blocks: usize,
    #[case] tail_columns: usize,
    #[case] workers: usize,
    #[case] expected_kind: OutputTileSplitKind,
    #[case] operand_kind: TestOperandKind,
    #[case] orientation: TestRightOrientation,
) -> Result<(), KernelError> {
    // Given: lane-scaled geometries exercising row, column, and 2D plans on any SIMD width.
    let lanes: Arc<dyn OutputLaneEvaluator> =
        Arc::new(crate::backend_adapter::PortableOutputLanes::new());
    let columns = column_blocks * lanes.lanes() + tail_columns;
    let geometry = TileProductGeometry {
        rows,
        terms: 37,
        columns,
        orientation,
    };
    let plan = OutputTilePlan::new(OutputTileValues {
        rows,
        columns,
        workers,
        total_work: rows * columns * geometry.terms,
        minimum_work: 1,
        row_alignment: 8,
        column_alignment: lanes.lanes(),
    })?;
    assert_eq!(plan.split_kind(), expected_kind);
    assert_eq!(plan.partition_count(), workers);
    let counter = Arc::new(CountingExecutor {
        workers,
        dispatched_jobs: AtomicUsize::new(0),
    });
    let serial_execution = MatrixProductExecution {
        workers: 1,
        minimum_work_per_worker: 1,
        executor: None,
        output_lanes: Some(lanes.clone()),
        completed_products: None,
    };
    let parallel_execution = MatrixProductExecution {
        workers,
        minimum_work_per_worker: 1,
        executor: Some(counter.clone()),
        output_lanes: Some(lanes),
        completed_products: None,
    };
    // When: matrix_product evaluates on 1 worker and on the target worker count.
    let (serial, parallel) =
        evaluate_operand_pair(geometry, operand_kind, serial_execution, parallel_execution)?;
    // Then: all requested workers ran and every output bit matches serial execution.
    let dispatched = counter.dispatched_jobs.load(Ordering::SeqCst);
    assert_eq!(dispatched, usize::from(workers > 1) * workers);
    assert_eq!(
        parallel
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        serial
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    Ok(())
}
