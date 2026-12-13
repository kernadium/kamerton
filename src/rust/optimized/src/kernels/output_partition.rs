//! Disjoint CPU output partitions inherited from the scoped-thread mechanism.
//!
//! No numerical reduction crosses a worker boundary. Geometry and minimum work
//! are explicit inputs: this module assumes no cache-line size, ISA or host tuning.

mod tile_plan;

pub use tile_plan::OutputTilePlan;

use super::KernelError;
use super::{PartitionExecutor, ScopedPartitionJob};

/// One disjoint output tile owned by a worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputTilePartition {
    /// First logical output row owned by this tile.
    pub first_row: usize,
    /// Number of logical output rows owned by this tile.
    pub row_count: usize,
    /// First logical output column owned by this tile.
    pub first_column: usize,
    /// Number of logical output columns owned by this tile.
    pub column_count: usize,
}

/// Shape family selected by [`OutputTilePlan`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputTileSplitKind {
    /// Complete output rows with contiguous storage (`column_count == columns`).
    Rows,
    /// Single-row column slices with contiguous storage (`row_count == 1`, `column_count < columns`).
    Columns,
    /// Two-dimensional row-block by column-range tiles (`row_count > 1`, `column_count < columns`).
    TwoDimensional,
}

/// Disjoint mutable output storage for one tile, either contiguous or per-row column segments.
pub enum OutputTileBuffer<'output, Element> {
    /// Contiguous row-major tile storage (`row_count * column_count` elements).
    Contiguous(&'output mut [Element]),
    /// Disjoint per-row column segments for a two-dimensional tile; each slice has `column_count` elements.
    RowSlices(Vec<&'output mut [Element]>),
}

impl<Element> OutputTileBuffer<'_, Element> {
    /// Returns the number of rows owned by this tile buffer.
    #[must_use]
    #[inline(always)]
    pub fn row_count(&self, column_count: usize) -> usize {
        match self {
            Self::Contiguous(slice) => slice.len() / column_count,
            Self::RowSlices(rows) => rows.len(),
        }
    }

    /// Borrows the exact mutable slice for `local_row` (`0..row_count`), length `column_count`.
    #[inline(always)]
    pub fn row_mut(&mut self, local_row: usize, column_count: usize) -> &mut [Element] {
        match self {
            Self::Contiguous(slice) => {
                let start = local_row * column_count;
                &mut slice[start..start + column_count]
            }
            Self::RowSlices(rows) => rows[local_row],
        }
    }
}

/// Caller-owned tile partition inputs supporting row, column, and two-dimensional tiling.
#[derive(Clone, Copy, Debug)]
pub struct OutputTileValues {
    /// Complete output rows.
    pub rows: usize,
    /// Elements in each output row.
    pub columns: usize,
    /// Explicit upper bound on workers.
    pub workers: usize,
    /// Declared scalar work for this operation.
    pub total_work: usize,
    /// Minimum work before another worker is used.
    pub minimum_work: usize,
    /// Preferred whole-row block granularity (for example microkernel row tile height).
    pub row_alignment: usize,
    /// Output-column alignment (typically vector lane width) when splitting columns.
    pub column_alignment: usize,
}

/// A contiguous whole-row ownership range in a fresh output buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputPartition {
    /// First logical output row owned by this partition.
    pub first_row: usize,
    /// Number of complete output rows owned by this partition.
    pub row_count: usize,
}

/// Checked partition geometry, independent of thread scheduling or arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowPartitionPlan {
    rows: usize,
    columns: usize,
    rows_per_partition: usize,
}

/// Caller-owned partition inputs; no implicit hardware or tuning discovery.
#[derive(Clone, Copy, Debug)]
pub struct RowPartitionValues {
    /// Complete output rows.
    pub rows: usize,
    /// Elements in each output row.
    pub columns: usize,
    /// Explicit upper bound on workers.
    pub workers: usize,
    /// Declared scalar work for this operation.
    pub total_work: usize,
    /// Minimum work before another worker is used.
    pub minimum_work: usize,
    /// Whole-row ownership alignment.
    pub row_alignment: usize,
}

impl RowPartitionPlan {
    /// Resolves a bounded worker count from explicit caller-owned execution values.
    ///
    /// `minimum_work` is the caller's declared work threshold, not a host guess;
    /// `row_alignment` is a caller-declared ownership granularity, not a cache query.
    ///
    /// # Errors
    /// Refuses zero geometry, worker count or threshold and checked-address overflow.
    pub fn new(values: RowPartitionValues) -> Result<Self, KernelError> {
        let RowPartitionValues {
            rows,
            columns,
            workers,
            total_work,
            minimum_work,
            row_alignment,
        } = values;
        if rows == 0 || columns == 0 {
            return Err(KernelError::InvalidShape);
        }
        if workers == 0 || minimum_work == 0 || row_alignment == 0 {
            return Err(KernelError::InvalidExecution);
        }
        rows.checked_mul(columns)
            .ok_or(KernelError::AddressOverflow)?;
        let affordable = (total_work / minimum_work).max(1);
        let effective = workers.min(affordable).min(rows);
        let unaligned = rows.div_ceil(effective);
        let rows_per_partition = unaligned
            .checked_next_multiple_of(row_alignment)
            .ok_or(KernelError::AddressOverflow)?;
        rows_per_partition
            .checked_mul(columns)
            .ok_or(KernelError::AddressOverflow)?;
        Ok(Self {
            rows,
            columns,
            rows_per_partition,
        })
    }

    /// Returns the complete logical output extent, checked during construction.
    #[must_use]
    pub const fn element_count(self) -> usize {
        self.rows * self.columns
    }

    /// Returns the number of actually nonempty output partitions.
    #[must_use]
    pub const fn partition_count(self) -> usize {
        self.rows.div_ceil(self.rows_per_partition)
    }

    /// Transfers only disjoint borrowed slices into an explicit scoped executor.
    ///
    /// # Errors
    /// Refuses storage/allocation or executor failure before publishing a fresh candidate.
    pub fn for_each_with_executor<Element: Send>(
        self,
        output: &mut [Element],
        body: impl Fn(OutputPartition, &mut [Element]) + Send + Sync,
        executor: &dyn PartitionExecutor,
    ) -> Result<(), KernelError> {
        if output.len() != self.element_count() {
            return Err(KernelError::StorageExtent);
        }
        if self.partition_count() == 1 {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for (partition, chunk) in self.partitions(output) {
                    body(partition, chunk);
                }
            }))
            .map_err(|_| KernelError::WorkerFailure);
        }
        let mut jobs: Vec<ScopedPartitionJob<'_>> = Vec::new();
        jobs.try_reserve_exact(self.partition_count())
            .map_err(|_| KernelError::Allocation)?;
        let body = &body;
        for (partition, chunk) in self.partitions(output) {
            jobs.push(Box::new(move || body(partition, chunk)));
        }
        executor.execute(jobs)
    }

    /// Runs one closure per disjoint whole-row slice, joining before return.
    ///
    /// The closure owns its output slice. Inputs may be borrowed immutably;
    /// no mutex, floating-point atomic or persistent worker pool is involved.
    ///
    /// # Errors
    /// Refuses a buffer whose extent differs before any closure can mutate it.
    pub fn for_each<Element: Send>(
        self,
        output: &mut [Element],
        body: impl Fn(OutputPartition, &mut [Element]) + Send + Sync,
    ) -> Result<(), KernelError> {
        if output.len() != self.element_count() {
            return Err(KernelError::StorageExtent);
        }
        if self.partition_count() == 1 {
            for (partition, chunk) in self.partitions(output) {
                body(partition, chunk);
            }
            return Ok(());
        }
        std::thread::scope(|scope| {
            for (partition, chunk) in self.partitions(output) {
                let body = &body;
                scope.spawn(move || body(partition, chunk));
            }
        });
        Ok(())
    }

    fn partitions<Element>(
        self,
        output: &mut [Element],
    ) -> impl Iterator<Item = (OutputPartition, &mut [Element])> {
        output
            .chunks_mut(self.rows_per_partition * self.columns)
            .enumerate()
            .map(move |(index, chunk)| {
                let partition = OutputPartition {
                    first_row: index * self.rows_per_partition,
                    row_count: chunk.len() / self.columns,
                };
                (partition, chunk)
            })
    }
}
