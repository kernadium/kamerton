//! Owned-pool lifecycle and borrowed-job controls, without timing or ISA claims.

use super::*;
use crate::kernels::RowPartitionPlan;
use rstest::rstest;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn should_refuse_zero_workers_when_a_pool_is_created() {
    // Given: an explicit zero-worker request must not select a host default.
    // When: the owned pool is constructed.
    let result = PersistentWorkerPool::new(0);
    // Then: no worker is started and no substitution occurs.
    assert_eq!(result.err(), Some(KernelError::InvalidExecution));
}

#[test]
fn should_join_all_workers_when_one_shutdown_reports_failure() -> Result<(), io::Error> {
    // Given: one physical worker unwinds and another records its completed exit.
    let exited = Arc::new(AtomicBool::new(false));
    let observed = exited.clone();
    let mut threads = vec![
        std::thread::Builder::new()
            .spawn(|| std::panic::resume_unwind(Box::new("planted shutdown failure")))?,
        std::thread::Builder::new().spawn(move || observed.store(true, Ordering::SeqCst))?,
    ];
    // When: the pool's existing shutdown join edge receives both handles.
    let result = join(&mut threads);
    // Then: it reports failure only after both workers are joined and custody is drained.
    assert_eq!(result, Err(KernelError::WorkerFailure));
    assert!(threads.is_empty());
    assert!(exited.load(Ordering::SeqCst));
    Ok(())
}

#[test]
fn should_reuse_the_same_workers_when_borrowed_partition_jobs_repeat() -> Result<(), KernelError> {
    // Given: two owned workers and borrowed output with an uneven row tail.
    let pool = PersistentWorkerPool::new(2)?;
    let workers: Vec<_> = pool
        .threads
        .iter()
        .map(|thread| thread.thread().id())
        .collect();
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows: 9,
        columns: 3,
        workers: 2,
        total_work: 27,
        minimum_work: 1,
        row_alignment: 1,
    })?;
    let seen = Mutex::new(Vec::new());
    // When: three jobs reuse the pool with fresh stack borrows on each call.
    for run in 0..3 {
        let mut output = [0; 27];
        plan.for_each_with_executor(
            &mut output,
            |partition, chunk| {
                if let Ok(mut seen) = seen.lock() {
                    seen.push(std::thread::current().id());
                }
                for (index, value) in chunk.iter_mut().enumerate() {
                    *value = partition.first_row * 3 + index + run;
                }
            },
            &pool,
        )?;
        // Then: every element is written exactly in its owned range, without replacing workers.
        assert_eq!(output, std::array::from_fn(|index| index + run));
    }
    assert_eq!(
        workers,
        pool.threads
            .iter()
            .map(|thread| thread.thread().id())
            .collect::<Vec<_>>()
    );
    let seen = seen.lock().map_err(|_| KernelError::WorkerFailure)?;
    assert_eq!(seen.len(), 6);
    assert!(seen.iter().all(|thread| workers.contains(thread)));
    Ok(())
}

#[rstest]
#[case::explicit(true)]
#[case::implicit(false)]
fn should_join_every_worker_when_the_pool_is_closed(
    #[case] explicit: bool,
) -> Result<(), KernelError> {
    // Given: each real worker records exit only after its complete runtime loop returns.
    let exits = Arc::new(AtomicUsize::new(0));
    let pool = PersistentWorkerPool::build(2, |thread| {
        let exits = exits.clone();
        std::thread::Builder::new().spawn(move || {
            thread.run();
            exits.fetch_add(1, Ordering::SeqCst);
        })
    })?;
    // When: the explicit or RAII shutdown owns the last pool reference.
    if explicit {
        pool.shutdown()?;
    } else {
        drop(pool);
    }
    // Then: both physical threads have exited before shutdown returns.
    assert_eq!(exits.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn should_join_started_workers_when_a_later_worker_cannot_start() {
    // Given: the first real worker starts, but the second start reports an OS failure.
    let exited = Arc::new(AtomicBool::new(false));
    let mut starts = 0;
    // When: pool construction receives the injected start refusal.
    let result = PersistentWorkerPool::build(2, |thread| {
        starts += 1;
        if starts == 2 {
            return Err(io::Error::other("planted worker start refusal"));
        }
        let exited = exited.clone();
        std::thread::Builder::new().spawn(move || {
            thread.run();
            exited.store(true, Ordering::SeqCst);
        })
    });
    // Then: the partially started thread is joined, not detached or retained as a smaller pool.
    assert_eq!(result.err(), Some(KernelError::WorkerStart));
    assert!(exited.load(Ordering::SeqCst));
}

#[test]
fn should_join_surviving_jobs_and_remain_usable_when_one_job_unwinds() -> Result<(), KernelError> {
    // Given: a real pool, one planted unwind and one independently completing borrowed job.
    let pool = PersistentWorkerPool::new(2)?;
    let mut completed = false;
    // When: the scoped batch contains a failing job.
    let result = pool.execute(vec![
        Box::new(|| std::panic::resume_unwind(Box::new("planted job failure"))),
        Box::new(|| completed = true),
    ]);
    // Then: refusal follows all jobs joining, and the same workers accept the next stack borrow.
    assert_eq!(result, Err(KernelError::WorkerFailure));
    assert!(completed);
    let mut recovered = false;
    pool.execute(vec![Box::new(|| recovered = true)])?;
    assert!(recovered);
    Ok(())
}

#[test]
fn should_reuse_the_owned_registry_when_work_is_nested() -> Result<(), KernelError> {
    // Given: two real workers, with no global pool or nested worker construction.
    let pool = PersistentWorkerPool::new(2)?;
    let mut nested = false;
    // When: an owned worker schedules another scope on that same pool.
    pool.execute(vec![Box::new(|| {
        let result = pool.execute(vec![Box::new(|| nested = true)]);
        assert_eq!(result, Ok(()));
    })])?;
    // Then: the nested borrow has completed with the original fixed worker count.
    assert!(nested);
    assert_eq!(pool.threads.len(), 2);
    Ok(())
}

#[rstest]
#[case::empty(0)]
#[case::exceeds_workers(3)]
fn should_refuse_invalid_job_counts_when_a_scope_is_requested(
    #[case] count: usize,
) -> Result<(), KernelError> {
    // Given: an explicit two-worker pool and invalid borrowed job counts.
    let pool = PersistentWorkerPool::new(2)?;
    let jobs = (0..count)
        .map(|_| -> ScopedPartitionJob<'_> { Box::new(|| ()) })
        .collect();
    // When: a scope is submitted without lawful geometry.
    let result = pool.execute(jobs);
    // Then: no empty success or unexpected concurrency is reported.
    assert_eq!(result, Err(KernelError::InvalidExecution));
    Ok(())
}

#[test]
fn should_refuse_storage_before_any_job_when_the_output_extent_differs() -> Result<(), KernelError>
{
    // Given: one destination is missing from a valid two-row plan.
    let pool = PersistentWorkerPool::new(2)?;
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows: 2,
        columns: 1,
        workers: 2,
        total_work: 2,
        minimum_work: 1,
        row_alignment: 1,
    })?;
    let mut output = [42];
    let called = AtomicBool::new(false);
    // When: scoped borrowing validates the extent.
    let result = plan.for_each_with_executor(
        &mut output,
        |_, _| {
            called.store(true, Ordering::SeqCst);
        },
        &pool,
    );
    // Then: no job or partial mutation is visible.
    assert_eq!(result, Err(KernelError::StorageExtent));
    assert_eq!(output, [42]);
    assert!(!called.load(Ordering::SeqCst));
    Ok(())
}
