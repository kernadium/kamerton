//! Pre-packed BF16 column-strip weight panels tied to one prepared compute generation.
//!
//! Each panel stores a transposed projection weight matrix `W^T` of logical shape `[K, N]` in
//! contiguous strips of `panel_width` output columns (`[ceil(N / panel_width), K, panel_width]`),
//! zero-padded beyond `N` with `+0.0` BF16. Values are never widened or altered during packing.

use kamerton_dtypes::BFloat16;

use super::{
    KernelError, MatrixProductExecution, MatrixView, RowPartitionPlan, RowPartitionValues,
};

/// Minimum scalar work per worker when parallelizing panel packing across output blocks.
const PACK_MINIMUM_WORK_PER_WORKER: usize = 1 << 16;

/// Generation-owned pre-packed BF16 representation of a transposed projection matrix `W^T` (`[K, N]`).
#[derive(Clone, Debug)]
pub struct PackedBFloat16Panel {
    rows: usize,
    columns: usize,
    panel_width: usize,
    values: Vec<BFloat16>,
}

/// Borrowed column-aligned view over one or more contiguous `panel_width` strips of a packed panel.
#[derive(Clone, Copy, Debug)]
pub struct PackedBFloat16Slice<'values> {
    rows: usize,
    columns: usize,
    panel_width: usize,
    values: &'values [BFloat16],
}

impl PackedBFloat16Panel {
    /// Packs row-major projection weights `[N, K]` into transposed `[ceil(N / panel_width), K, panel_width]`
    /// BF16 strips, preserving exact BF16 bits and zero-padding tail columns beyond `N`.
    ///
    /// # Errors
    /// Refuses zero/unaligned panel width, empty shapes, address overflow, or allocation failure.
    pub fn pack_transposed(
        weights: MatrixView<'_, BFloat16>,
        panel_width: usize,
        execution: &MatrixProductExecution,
    ) -> Result<Self, KernelError> {
        if panel_width == 0 {
            return Err(KernelError::InvalidExecution);
        }
        let columns = weights.rows();
        let rows = weights.columns();
        let block_count = columns.div_ceil(panel_width);
        let block_stride = rows
            .checked_mul(panel_width)
            .ok_or(KernelError::AddressOverflow)?;
        let total = block_count
            .checked_mul(block_stride)
            .ok_or(KernelError::AddressOverflow)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(total)
            .map_err(|_| KernelError::Allocation)?;
        values.resize(total, BFloat16::from_bits(0));
        let plan = RowPartitionPlan::new(RowPartitionValues {
            rows: block_count,
            columns: block_stride,
            workers: execution.workers,
            total_work: total,
            minimum_work: PACK_MINIMUM_WORK_PER_WORKER,
            row_alignment: 1,
        })?;
        execution.for_each(plan, &mut values, |partition, destination| {
            pack_block_range(weights, panel_width, partition.first_row, destination);
        })?;
        Ok(Self {
            rows,
            columns,
            panel_width,
            values,
        })
    }

    /// Logical contraction dimension `K`.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Logical output width `N`.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Strip width `NR` in BF16 elements.
    #[must_use]
    pub const fn panel_width(&self) -> usize {
        self.panel_width
    }

    /// Actual packed storage bytes owned by this panel.
    #[must_use]
    pub fn byte_count(&self) -> usize {
        size_of_val(self.values.as_slice())
    }

    /// Borrows a zero-copy column slice starting on a `panel_width` boundary, or `None` if unaligned.
    #[must_use]
    pub fn slice_columns(
        &self,
        first_column: usize,
        column_count: usize,
    ) -> Option<PackedBFloat16Slice<'_>> {
        if column_count == 0
            || first_column > self.columns
            || column_count > self.columns - first_column
            || !first_column.is_multiple_of(self.panel_width)
        {
            return None;
        }
        let first_block = first_column / self.panel_width;
        let blocks = column_count.div_ceil(self.panel_width);
        let block_stride = self.rows * self.panel_width;
        let start = first_block * block_stride;
        let end = (first_block + blocks) * block_stride;
        Some(PackedBFloat16Slice {
            rows: self.rows,
            columns: column_count,
            panel_width: self.panel_width,
            values: self.values.get(start..end)?,
        })
    }
}

impl<'values> PackedBFloat16Slice<'values> {
    /// Logical contraction dimension `K`.
    #[must_use]
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Logical active column count in this slice.
    #[must_use]
    pub const fn columns(self) -> usize {
        self.columns
    }

    /// Strip width `NR` in BF16 elements.
    #[must_use]
    pub const fn panel_width(self) -> usize {
        self.panel_width
    }

    /// Number of packed `panel_width` strips in this slice.
    #[must_use]
    pub const fn block_count(self) -> usize {
        self.columns.div_ceil(self.panel_width)
    }

    /// Borrows the contiguous `K * panel_width` BF16 storage of strip `block`.
    #[must_use]
    #[inline(always)]
    pub fn block(self, block: usize) -> &'values [BFloat16] {
        let stride = self.rows * self.panel_width;
        &self.values[block * stride..(block + 1) * stride]
    }
}

fn pack_block_range(
    weights: MatrixView<'_, BFloat16>,
    panel_width: usize,
    first_block: usize,
    destination: &mut [BFloat16],
) {
    let rows = weights.columns();
    let columns = weights.rows();
    let block_stride = rows * panel_width;
    for (local_block, block_dst) in destination.chunks_exact_mut(block_stride).enumerate() {
        let col_base = (first_block + local_block) * panel_width;
        let active = (columns - col_base).min(panel_width);
        pack_one_block(weights, col_base, active, panel_width, block_dst);
    }
}

fn pack_one_block(
    weights: MatrixView<'_, BFloat16>,
    col_base: usize,
    active: usize,
    panel_width: usize,
    block_dst: &mut [BFloat16],
) {
    let rows = weights.columns();
    for lane in 0..active {
        if let Some(src_row) = weights.contiguous_row(col_base + lane, 0, rows) {
            for (k, &value) in src_row.iter().enumerate() {
                block_dst[k * panel_width + lane] = value;
            }
        } else {
            for k in 0..rows {
                block_dst[k * panel_width + lane] = weights.load_raw(col_base + lane, k);
            }
        }
    }
}
