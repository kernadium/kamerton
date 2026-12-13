//! Checked row-and-column output tile partitioning without changing contraction order.

use core::cmp::Reverse;

use super::super::{KernelError, PartitionExecutor, ScopedPartitionJob};
use super::{
    OutputTileBuffer, OutputTilePartition, OutputTileSplitKind, OutputTileValues, RowPartitionPlan,
    RowPartitionValues,
};

/// Checked output partition plan supporting whole-row, single-row column, and 2D tiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputTilePlan {
    rows: usize,
    columns: usize,
    rows_per_partition: usize,
    column_partitions: usize,
    column_alignment: usize,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum RowStepAlignment {
    Aligned,
    Unaligned,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct TileScore {
    reverse_partition_count: Reverse<usize>,
    maximum_tile_elements: usize,
    row_step_alignment: RowStepAlignment,
    column_partitions: usize,
}

#[derive(Clone, Copy, Debug)]
struct TileCandidate {
    rows_per_partition: usize,
    column_partitions: usize,
    score: TileScore,
}

struct PreparedTile<'output, Element, State> {
    tile: OutputTilePartition,
    state: State,
    output: OutputTileBuffer<'output, Element>,
}

#[derive(Clone, Copy, Debug)]
struct ColumnSpan {
    first_column: usize,
    column_count: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InlinePanicPolicy {
    Propagate,
    CatchAsWorkerFailure,
}

impl OutputTilePlan {
    /// Resolves a whole-row, column, or 2D tile plan without changing contraction order.
    ///
    /// # Errors
    /// Refuses zero geometry, worker count, alignment, threshold, or checked-address overflow.
    pub fn new(values: OutputTileValues) -> Result<Self, KernelError> {
        if values.column_alignment == 0 {
            return Err(KernelError::InvalidExecution);
        }
        let row_plan = RowPartitionPlan::new(RowPartitionValues {
            rows: values.rows,
            columns: values.columns,
            workers: values.workers,
            total_work: values.total_work,
            minimum_work: values.minimum_work,
            row_alignment: values.row_alignment,
        })?;
        let affordable = (values.total_work / values.minimum_work).max(1);
        let effective = values.workers.min(affordable);
        if effective <= 1 || row_plan.partition_count() >= effective {
            return Ok(Self {
                rows: values.rows,
                columns: values.columns,
                rows_per_partition: row_plan.rows_per_partition,
                column_partitions: 1,
                column_alignment: values.column_alignment,
            });
        }
        let selected = select_best_tile(values, row_plan, effective)?;
        Ok(Self {
            rows: values.rows,
            columns: values.columns,
            rows_per_partition: selected.rows_per_partition,
            column_partitions: selected.column_partitions,
            column_alignment: values.column_alignment,
        })
    }

    /// Returns the complete logical output extent, checked during construction.
    #[must_use]
    pub const fn element_count(self) -> usize {
        self.rows * self.columns
    }

    /// Returns the number of nonempty disjoint output tiles.
    #[must_use]
    pub const fn partition_count(self) -> usize {
        self.rows.div_ceil(self.rows_per_partition) * self.column_partitions
    }

    /// Returns whether this plan splits whole rows, single-row columns, or 2D tiles.
    #[must_use]
    pub const fn split_kind(self) -> OutputTileSplitKind {
        if self.column_partitions <= 1 {
            OutputTileSplitKind::Rows
        } else if self.rows_per_partition == 1 || self.rows == 1 {
            OutputTileSplitKind::Columns
        } else {
            OutputTileSplitKind::TwoDimensional
        }
    }

    /// Prepares per-tile state fallibly, then executes all disjoint tiles on `executor` or inline.
    ///
    /// # Errors
    /// Refuses storage extent, preparation errors, allocation, or worker failure.
    pub fn try_for_each_with_executor<Element: Send, State: Send>(
        self,
        output: &mut [Element],
        mut prepare: impl FnMut(OutputTilePartition) -> Result<State, KernelError>,
        body: impl Fn(OutputTilePartition, State, &mut OutputTileBuffer<'_, Element>) + Send + Sync,
        executor: Option<&dyn PartitionExecutor>,
    ) -> Result<(), KernelError> {
        if output.len() != self.element_count() {
            return Err(KernelError::StorageExtent);
        }
        let count = self.partition_count();
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(count)
            .map_err(|_| KernelError::Allocation)?;
        self.visit_buffers(output, |tile, buffer| {
            prepared.push(PreparedTile {
                tile,
                state: prepare(tile)?,
                output: buffer,
            });
            Ok(())
        })?;
        if count == 1 {
            let policy = match executor {
                Some(_) => InlinePanicPolicy::CatchAsWorkerFailure,
                None => InlinePanicPolicy::Propagate,
            };
            return execute_inline(prepared, body, policy);
        }
        dispatch_prepared_tiles(prepared, body, executor)
    }

    fn column_span(self, column_partition_index: usize) -> ColumnSpan {
        if self.column_partitions <= 1 {
            return ColumnSpan {
                first_column: 0,
                column_count: self.columns,
            };
        }
        let total_blocks = self.columns.div_ceil(self.column_alignment);
        let base_blocks = total_blocks / self.column_partitions;
        let remainder_blocks = total_blocks % self.column_partitions;
        let start_blocks =
            column_partition_index * base_blocks + column_partition_index.min(remainder_blocks);
        let block_count = base_blocks + usize::from(column_partition_index < remainder_blocks);
        let first_column = start_blocks * self.column_alignment;
        let end_column = (start_blocks + block_count)
            .saturating_mul(self.column_alignment)
            .min(self.columns);
        ColumnSpan {
            first_column,
            column_count: end_column - first_column,
        }
    }

    fn visit_buffers<'output, Element>(
        self,
        output: &'output mut [Element],
        mut visitor: impl FnMut(
            OutputTilePartition,
            OutputTileBuffer<'output, Element>,
        ) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        match self.split_kind() {
            OutputTileSplitKind::Rows => self.visit_row_buffers(output, &mut visitor),
            OutputTileSplitKind::Columns => self.visit_column_buffers(output, &mut visitor),
            OutputTileSplitKind::TwoDimensional => self.visit_grid_buffers(output, &mut visitor),
        }
    }

    fn visit_row_buffers<'output, Element>(
        self,
        output: &'output mut [Element],
        visitor: &mut impl FnMut(
            OutputTilePartition,
            OutputTileBuffer<'output, Element>,
        ) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let elements_per_partition = self.rows_per_partition * self.columns;
        for (row_block_index, chunk) in output.chunks_mut(elements_per_partition).enumerate() {
            let tile = OutputTilePartition {
                first_row: row_block_index * self.rows_per_partition,
                row_count: chunk.len() / self.columns,
                first_column: 0,
                column_count: self.columns,
            };
            visitor(tile, OutputTileBuffer::Contiguous(chunk))?;
        }
        Ok(())
    }

    fn visit_column_buffers<'output, Element>(
        self,
        output: &'output mut [Element],
        visitor: &mut impl FnMut(
            OutputTilePartition,
            OutputTileBuffer<'output, Element>,
        ) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        for (row_index, mut remaining) in output.chunks_mut(self.columns).enumerate() {
            for column_index in 0..self.column_partitions {
                let span = self.column_span(column_index);
                let (chunk, tail) = remaining.split_at_mut(span.column_count);
                remaining = tail;
                let tile = OutputTilePartition {
                    first_row: row_index,
                    row_count: 1,
                    first_column: span.first_column,
                    column_count: span.column_count,
                };
                visitor(tile, OutputTileBuffer::Contiguous(chunk))?;
            }
        }
        Ok(())
    }

    fn visit_grid_buffers<'output, Element>(
        self,
        output: &'output mut [Element],
        visitor: &mut impl FnMut(
            OutputTilePartition,
            OutputTileBuffer<'output, Element>,
        ) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let elements_per_row_block = self.rows_per_partition * self.columns;
        for (row_block_index, row_block) in output.chunks_mut(elements_per_row_block).enumerate() {
            let block_rows = row_block.len() / self.columns;
            let first_row = row_block_index * self.rows_per_partition;
            let mut buckets: Vec<Vec<&'output mut [Element]>> = Vec::new();
            buckets
                .try_reserve_exact(self.column_partitions)
                .map_err(|_| KernelError::Allocation)?;
            for _ in 0..self.column_partitions {
                let mut rows = Vec::new();
                rows.try_reserve_exact(block_rows)
                    .map_err(|_| KernelError::Allocation)?;
                buckets.push(rows);
            }
            for mut remaining in row_block.chunks_mut(self.columns) {
                for (column_index, bucket) in buckets.iter_mut().enumerate() {
                    let span = self.column_span(column_index);
                    let (segment, tail) = remaining.split_at_mut(span.column_count);
                    remaining = tail;
                    bucket.push(segment);
                }
            }
            for (column_index, row_slices) in buckets.into_iter().enumerate() {
                let span = self.column_span(column_index);
                let tile = OutputTilePartition {
                    first_row,
                    row_count: block_rows,
                    first_column: span.first_column,
                    column_count: span.column_count,
                };
                visitor(tile, OutputTileBuffer::RowSlices(row_slices))?;
            }
        }
        Ok(())
    }
}

fn select_best_tile(
    values: OutputTileValues,
    row_plan: RowPartitionPlan,
    effective: usize,
) -> Result<TileCandidate, KernelError> {
    let mut best = TileCandidate {
        rows_per_partition: row_plan.rows_per_partition,
        column_partitions: 1,
        score: TileScore {
            reverse_partition_count: Reverse(row_plan.partition_count()),
            row_step_alignment: RowStepAlignment::Aligned,
            maximum_tile_elements: row_plan.rows_per_partition.min(values.rows) * values.columns,
            column_partitions: 1,
        },
    };
    let maximum_aligned_row_blocks = values.rows.div_ceil(values.row_alignment);
    for target_row_blocks in 1..=effective.min(maximum_aligned_row_blocks) {
        let rows_per_partition = values
            .rows
            .div_ceil(target_row_blocks)
            .checked_next_multiple_of(values.row_alignment)
            .ok_or(KernelError::AddressOverflow)?;
        if let Some(candidate) = evaluate_candidate(
            values,
            effective,
            rows_per_partition,
            RowStepAlignment::Aligned,
        )? && candidate.score < best.score
        {
            best = candidate;
        }
    }
    for target_row_blocks in 1..=effective.min(values.rows) {
        let rows_per_partition = values.rows.div_ceil(target_row_blocks);
        if let Some(candidate) = evaluate_candidate(
            values,
            effective,
            rows_per_partition,
            RowStepAlignment::Unaligned,
        )? && candidate.score < best.score
        {
            best = candidate;
        }
    }
    Ok(best)
}

fn evaluate_candidate(
    values: OutputTileValues,
    effective: usize,
    rows_per_partition: usize,
    row_step_alignment: RowStepAlignment,
) -> Result<Option<TileCandidate>, KernelError> {
    rows_per_partition
        .checked_mul(values.columns)
        .ok_or(KernelError::AddressOverflow)?;
    let row_partitions = values.rows.div_ceil(rows_per_partition);
    if row_partitions > effective {
        return Ok(None);
    }
    let total_column_blocks = values.columns.div_ceil(values.column_alignment);
    let column_partitions = (effective / row_partitions).min(total_column_blocks);
    if column_partitions == 0 {
        return Ok(None);
    }
    let total_partitions = row_partitions
        .checked_mul(column_partitions)
        .ok_or(KernelError::AddressOverflow)?;
    if total_partitions > effective {
        return Ok(None);
    }
    let maximum_column_blocks = total_column_blocks.div_ceil(column_partitions);
    let maximum_tile_columns = maximum_column_blocks
        .checked_mul(values.column_alignment)
        .ok_or(KernelError::AddressOverflow)?
        .min(values.columns);
    let maximum_tile_rows = rows_per_partition.min(values.rows);
    let maximum_tile_elements = maximum_tile_rows
        .checked_mul(maximum_tile_columns)
        .ok_or(KernelError::AddressOverflow)?;
    Ok(Some(TileCandidate {
        rows_per_partition,
        column_partitions,
        score: TileScore {
            reverse_partition_count: Reverse(total_partitions),
            row_step_alignment,
            maximum_tile_elements,
            column_partitions,
        },
    }))
}

fn dispatch_prepared_tiles<Element: Send, State: Send>(
    prepared: Vec<PreparedTile<'_, Element, State>>,
    body: impl Fn(OutputTilePartition, State, &mut OutputTileBuffer<'_, Element>) + Send + Sync,
    executor: Option<&dyn PartitionExecutor>,
) -> Result<(), KernelError> {
    match executor {
        Some(pool) => {
            let mut jobs: Vec<ScopedPartitionJob<'_>> = Vec::new();
            jobs.try_reserve_exact(prepared.len())
                .map_err(|_| KernelError::Allocation)?;
            let body = &body;
            for mut item in prepared {
                jobs.push(Box::new(move || {
                    body(item.tile, item.state, &mut item.output)
                }));
            }
            pool.execute(jobs)
        }
        None => {
            std::thread::scope(|scope| {
                let body = &body;
                for mut item in prepared {
                    scope.spawn(move || body(item.tile, item.state, &mut item.output));
                }
            });
            Ok(())
        }
    }
}

fn execute_inline<Element, State>(
    prepared: Vec<PreparedTile<'_, Element, State>>,
    body: impl Fn(OutputTilePartition, State, &mut OutputTileBuffer<'_, Element>),
    panic_policy: InlinePanicPolicy,
) -> Result<(), KernelError> {
    match panic_policy {
        InlinePanicPolicy::CatchAsWorkerFailure => {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                for mut item in prepared {
                    body(item.tile, item.state, &mut item.output);
                }
            }))
            .map_err(|_| KernelError::WorkerFailure)
        }
        InlinePanicPolicy::Propagate => {
            for mut item in prepared {
                body(item.tile, item.state, &mut item.output);
            }
            Ok(())
        }
    }
}
