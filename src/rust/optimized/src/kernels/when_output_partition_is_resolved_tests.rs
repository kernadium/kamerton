//! Exact partition coverage and adjacent pre-mutation refusal controls.

use super::{KernelError, MatrixView, RowPartitionPlan};

#[derive(Debug)]
struct RefuseScheduling;

impl super::PartitionExecutor for RefuseScheduling {
    fn workers(&self) -> usize {
        2
    }
    fn execute(&self, _jobs: Vec<super::ScopedPartitionJob<'_>>) -> Result<(), KernelError> {
        Err(KernelError::InvalidExecution)
    }
}

#[test]
fn should_run_inline_without_executor_dispatch_when_one_partition_owns_all_rows()
-> Result<(), KernelError> {
    // Given: one whole-row partition and an executor that refuses any dispatch.
    let plan = RowPartitionPlan::new(super::RowPartitionValues {
        rows: 3,
        columns: 2,
        workers: 2,
        total_work: 6,
        minimum_work: 100,
        row_alignment: 8,
    })?;
    let mut output = [0; 6];
    // When: the ordinary explicit-executor path has no parallel work to submit.
    plan.for_each_with_executor(
        &mut output,
        |partition, chunk| {
            assert_eq!(
                partition,
                super::OutputPartition {
                    first_row: 0,
                    row_count: 3
                }
            );
            chunk.fill(7);
        },
        &RefuseScheduling,
    )?;
    // Then: the caller completed the job and never invoked the refusing executor.
    assert_eq!(output, [7; 6]);
    Ok(())
}

#[test]
fn should_return_worker_failure_when_an_inline_executor_job_unwinds() -> Result<(), KernelError> {
    // Given: the same single-partition execution path and a failing job.
    let plan = RowPartitionPlan::new(super::RowPartitionValues {
        rows: 1,
        columns: 1,
        workers: 2,
        total_work: 1,
        minimum_work: 100,
        row_alignment: 8,
    })?;
    let mut candidate = [0];
    // When: the inline job unwinds before a fresh result can be published.
    let result = plan.for_each_with_executor(
        &mut candidate,
        |_, _| {
            std::panic::resume_unwind(Box::new("planted inline job failure"));
        },
        &RefuseScheduling,
    );
    // Then: the explicit executor API retains its exact joined-failure taxonomy.
    assert_eq!(result, Err(KernelError::WorkerFailure));
    Ok(())
}

#[test]
fn should_cover_each_output_once_when_row_alignment_has_a_tail() -> Result<(), KernelError> {
    // Given: nineteen two-column rows, four requested workers and an eight-row ownership granule.
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows: 19,
        columns: 2,
        workers: 4,
        total_work: 100,
        minimum_work: 1,
        row_alignment: 8,
    })?;
    let mut output = vec![usize::MAX; 38];
    // When: each disjoint worker stamps its own logical row numbers.
    plan.for_each(&mut output, |partition, chunk| {
        for (local_row, row) in chunk.chunks_mut(2).enumerate() {
            row.fill(partition.first_row + local_row);
        }
    })?;
    // Then: all nineteen rows appear once, including the final three-row partition.
    assert_eq!(plan.partition_count(), 3);
    assert_eq!(
        output,
        (0..19).flat_map(|row| [row, row]).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn should_leave_bytes_unchanged_when_output_extent_is_wrong() -> Result<(), KernelError> {
    // Given: an output buffer one element shorter than the checked whole-row plan.
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows: 2,
        columns: 2,
        workers: 2,
        total_work: 4,
        minimum_work: 1,
        row_alignment: 1,
    })?;
    let mut output = [17; 3];
    // When: a closure that would overwrite every element is submitted.
    let result = plan.for_each(&mut output, |_, chunk| chunk.fill(0));
    // Then: extent validation refuses before the mutating closure can execute.
    assert_eq!(result, Err(KernelError::StorageExtent));
    assert_eq!(output, [17; 3]);
    Ok(())
}

#[test]
fn should_refuse_address_overflow_when_a_view_or_partition_cannot_fit() {
    // Given: dimensions whose checked address products cannot fit in usize.
    let storage = [1.0];
    // When: the view and ownership constructors validate their complete extents.
    let view = MatrixView::new(
        &storage,
        crate::kernels::MatrixLayout {
            rows: usize::MAX,
            columns: 2,
            row_stride: 2,
            column_stride: 1,
            offset: 0,
        },
    );
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows: usize::MAX,
        columns: 2,
        workers: 1,
        total_work: 1,
        minimum_work: 1,
        row_alignment: 1,
    });
    // Then: neither constructor admits wrapped addressing.
    assert!(matches!(view, Err(KernelError::AddressOverflow)));
    assert_eq!(plan, Err(KernelError::AddressOverflow));
}
