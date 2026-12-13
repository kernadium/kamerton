//! One portable kernel retains its pool and chooses inline or pooled jobs by existing geometry.

use super::*;
use crate::kernels::{
    OutputLaneMechanism, PartitionExecutor, RowPartitionPlan, RowPartitionValues,
    ScopedPartitionJob,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn should_keep_the_same_lanes_when_portable_execution_owns_the_worker_pool()
-> Result<(), EngineError> {
    // Given: the portable kernel's architecture-selected lanes on a one-worker host.
    let inline = portable_execution(1, crate::engine::MINIMUM_WORK_PER_WORKER)?;
    // When: the same portable kernel is composed with three workers and the shared threshold.
    let threshold = crate::engine::MINIMUM_WORK_PER_WORKER;
    let pooled = portable_execution(3, threshold)?;
    // Then: the same mechanism and physical lane count run on an owned three-worker pool,
    // with the threshold unchanged.
    let lanes = |execution: &MatrixProductExecution| {
        execution
            .output_lanes
            .as_ref()
            .map(|lanes| (lanes.mechanism(), lanes.lanes()))
    };
    assert_eq!(lanes(&pooled), lanes(&inline));
    assert_eq!(
        lanes(&pooled).map(|(mechanism, _)| mechanism),
        Some(OutputLaneMechanism::Portable)
    );
    assert!(
        pooled
            .executor
            .as_ref()
            .is_some_and(|executor| executor.workers() == 3)
    );
    assert_eq!(pooled.workers, 3);
    assert_eq!(pooled.minimum_work_per_worker, threshold);
    assert!(inline.executor.is_none());
    Ok(())
}

#[derive(Debug)]
struct ObservedPool {
    actual: Arc<dyn PartitionExecutor>,
    calls: Arc<AtomicUsize>,
}

impl PartitionExecutor for ObservedPool {
    fn workers(&self) -> usize {
        self.actual.workers()
    }

    fn execute(
        &self,
        jobs: Vec<ScopedPartitionJob<'_>>,
    ) -> Result<(), crate::kernels::KernelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.actual.execute(jobs)
    }
}

#[test]
fn should_dispatch_small_jobs_inline_and_large_jobs_on_the_same_portable_pool()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: one real retained pool and the unchanged ordinary work threshold.
    let threshold = crate::engine::MINIMUM_WORK_PER_WORKER;
    assert_eq!(threshold, 32768);
    let mut execution = portable_execution(3, threshold)?;
    let calls = Arc::new(AtomicUsize::new(0));
    execution.executor = Some(Arc::new(ObservedPool {
        actual: execution.executor.take().ok_or("portable pool absent")?,
        calls: calls.clone(),
    }));
    // When: GEMM's actual scheduling boundary sees small, large, small and large jobs.
    for (rows, columns, total_work, expected_calls) in [
        (4, 64, 4 * 64 * 64, 0),
        (24, 128, 24 * 128 * 128, 1),
        (4, 64, 4 * 64 * 64, 1),
        (24, 128, 24 * 128 * 128, 2),
    ] {
        let plan = RowPartitionPlan::new(RowPartitionValues {
            rows,
            columns,
            total_work,
            workers: execution.workers,
            minimum_work: execution.minimum_work_per_worker,
            row_alignment: 8, // Existing GEMM tile owns eight complete rows.
        })?;
        let mut output = vec![0_u8; rows * columns];
        execution.for_each(plan, &mut output, |_, values| values.fill(7))?;
        // Then: only large jobs enter the real pool, all jobs join, and the pool is reused.
        assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
        assert!(output.iter().all(|value| *value == 7));
    }
    Ok(())
}
