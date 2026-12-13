//! Column sums over rows with whole-column worker ownership and a fixed fold order.
//!
//! Parameter gradients such as the RMSNorm gain and the output bias are sums over the batch
//! rows, one sum per column. The columns are independent, so each worker owns complete
//! columns and no binary32 sum is ever split between workers.

use super::{KernelError, MatrixProductExecution, RowPartitionPlan, RowPartitionValues};

/// Returns `sums[column] = sum over rows of term(row, column)` for every column.
///
/// Every column's binary32 sum starts at zero and adds its terms in ascending row order,
/// exactly as one serial loop would, inside the single worker that owns that column. The
/// worker count and executor therefore change only which worker computes a column, never
/// its bits. The caller states the per-element arithmetic in `term`; this function owns
/// only the schedule and the fold order.
///
/// # Errors
/// Refuses zero columns, address overflow, invalid execution and joined worker failure.
/// No partial result is returned.
pub fn column_sums(
    rows: usize,
    columns: usize,
    execution: &MatrixProductExecution,
    term: impl Fn(usize, usize) -> f32 + Send + Sync,
) -> Result<Vec<f32>, KernelError> {
    let plan = RowPartitionPlan::new(RowPartitionValues {
        // Partition rows are the output columns: one owned sum per partition row.
        rows: columns,
        columns: 1,
        workers: execution.workers,
        total_work: rows
            .checked_mul(columns)
            .ok_or(KernelError::AddressOverflow)?,
        minimum_work: execution.minimum_work_per_worker,
        row_alignment: 1,
    })?;
    let mut sums = vec![0.0_f32; columns];
    execution.for_each(plan, &mut sums, |partition, owned_sums| {
        for row in 0..rows {
            for (offset, sum) in owned_sums.iter_mut().enumerate() {
                *sum += term(row, partition.first_row + offset);
            }
        }
    })?;
    Ok(sums)
}
