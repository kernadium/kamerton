//! Sizes rayon's global pool, which the CPU route's kernels run on, to the physical cores the
//! process may use. Left alone, rayon would start one worker per logical CPU.
//!
//! Only the CPU route runs on rayon, so only a request or session that selects it starts the pool;
//! the ROCm route and the refusals never read the machine's topology. An explicit
//! `RAYON_NUM_THREADS` stays the operator's choice. Only an earlier start of the pool can refuse
//! the build, and that pool then serves unchanged; the CPU route's output bits do not depend on
//! the worker count.

use std::{ffi::OsStr, num::NonZeroUsize};

use kamerton_contracts::v1::ExecutionConfiguration;

const RAYON_WORKER_VARIABLE: &str = "RAYON_NUM_THREADS";

/// Starts the global pool for an admitted request or session that selects the CPU route; every
/// other route leaves rayon alone.
pub(super) fn start_for_route(execution: &ExecutionConfiguration) {
    let named = std::env::var_os(RAYON_WORKER_VARIABLE);
    let read_physical_cores = || kamerton_host_runner::worker_count::physical_core_workers().ok();
    if let Some(workers) = pool_size(execution, named.as_deref(), read_physical_cores) {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(workers.get())
            .build_global();
    }
}

/// The pool size to build, or `None` to keep rayon's own: the route does not run on rayon, the
/// operator named a size, or the physical core count is unknown. The machine's topology is read
/// only when the route runs on rayon and no size is named.
fn pool_size(
    execution: &ExecutionConfiguration,
    named_workers: Option<&OsStr>,
    read_physical_cores: impl FnOnce() -> Option<NonZeroUsize>,
) -> Option<NonZeroUsize> {
    let runs_on_rayon = [
        super::execution::admitted_cpu_execution("bf16"),
        super::execution::admitted_cpu_execution("fp32"),
    ]
    .contains(execution);
    if runs_on_rayon && named_workers.is_none() {
        read_physical_cores()
    } else {
        None
    }
}

#[cfg(test)]
mod when_cpu_workers_are_started_tests;
