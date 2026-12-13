//! A kernel-owned scoped-work port, not a numerical implementation or capability selector.

use super::KernelError;
use std::fmt::Debug;

/// One exclusively owned job borrowing only until the executor returns.
pub type ScopedPartitionJob<'work> = Box<dyn FnOnce() + Send + 'work>;

/// Executes each supplied job exactly once and joins all work before returning.
///
/// Implementations own their worker lifetime. They must not use a global pool,
/// detach borrowed work, copy tensor storage, or launch another pool for nested jobs.
pub trait PartitionExecutor: Debug + Send + Sync {
    /// Returns the explicit, fixed number of owned workers.
    fn workers(&self) -> usize;

    /// Joins every job, including surviving jobs after another job unwinds.
    ///
    /// # Errors
    /// Refuses too many jobs or worker failure; callers discard their fresh output candidate.
    fn execute(&self, jobs: Vec<ScopedPartitionJob<'_>>) -> Result<(), KernelError>;
}
