//! Scoped borrowing over one explicitly owned, joined rayon-core pool.

use crate::kernels::{KernelError, PartitionExecutor, ScopedPartitionJob};
use rayon_core::{ThreadBuilder, ThreadPool, ThreadPoolBuilder};
use std::{
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    thread::JoinHandle,
};

/// A fixed-size pool that executes borrowed jobs without copying tensor storage.
#[derive(Debug)]
pub struct PersistentWorkerPool {
    pool: Option<ThreadPool>,
    threads: Vec<JoinHandle<()>>,
    workers: usize,
}

impl PersistentWorkerPool {
    /// Starts exactly the requested workers, independent of runtime environment defaults.
    ///
    /// # Errors
    /// Refuses zero workers, allocation, worker start or partial-start shutdown failure.
    pub fn new(workers: usize) -> Result<Self, KernelError> {
        Self::build(workers, spawn)
    }

    fn build(
        workers: usize,
        mut spawn: impl FnMut(ThreadBuilder) -> io::Result<JoinHandle<()>>,
    ) -> Result<Self, KernelError> {
        if workers == 0 {
            return Err(KernelError::InvalidExecution);
        }
        let mut threads = Vec::new();
        threads
            .try_reserve_exact(workers)
            .map_err(|_| KernelError::Allocation)?;
        let result = ThreadPoolBuilder::new()
            .num_threads(workers)
            .spawn_handler(|thread| {
                threads.push(spawn(thread)?);
                Ok(())
            })
            .build();
        match result {
            Ok(pool) if pool.current_num_threads() == workers => Ok(Self {
                pool: Some(pool),
                threads,
                workers,
            }),
            other => {
                drop(other);
                join(&mut threads)?;
                Err(KernelError::WorkerStart)
            }
        }
    }

    /// Stops the owned registry and joins every physical worker before returning.
    ///
    /// # Errors
    /// Refuses a worker shutdown failure only after all workers have been joined.
    pub fn shutdown(mut self) -> Result<(), KernelError> {
        self.close()
    }

    fn close(&mut self) -> Result<(), KernelError> {
        drop(self.pool.take());
        join(&mut self.threads)
    }
}

impl PartitionExecutor for PersistentWorkerPool {
    fn workers(&self) -> usize {
        self.workers
    }

    fn execute(&self, jobs: Vec<ScopedPartitionJob<'_>>) -> Result<(), KernelError> {
        if jobs.is_empty() || jobs.len() > self.workers {
            return Err(KernelError::InvalidExecution);
        }
        let pool = self.pool.as_ref().ok_or(KernelError::WorkerFailure)?;
        // Scope joins all borrowed jobs even after one panics; workers survive for the next call.
        // Nested calls use this same registry and therefore never create additional workers.
        catch_unwind(AssertUnwindSafe(|| {
            pool.scope(|scope| {
                for job in jobs {
                    scope.spawn(move |_| job());
                }
            })
        }))
        .map_err(|_| KernelError::WorkerFailure)
    }
}

impl Drop for PersistentWorkerPool {
    fn drop(&mut self) {
        // Scoped job failures are returned by execute before any output publication.
        // Rust Drop has no Result channel, and panicking here could abort during an
        // existing unwind. Explicit shutdown returns join failures; ordinary Drop
        // still joins every physical worker but cannot promise their exit status.
        let _ = self.close();
    }
}

fn spawn(thread: ThreadBuilder) -> io::Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(format!("kamerton-rust_optimized-worker-{}", thread.index()))
        .spawn(move || thread.run())
}

fn join(threads: &mut Vec<JoinHandle<()>>) -> Result<(), KernelError> {
    let mut failed = false;
    for thread in threads.drain(..) {
        failed |= thread.join().is_err();
    }
    if failed {
        Err(KernelError::WorkerFailure)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod when_persistent_workers_are_used_tests;
