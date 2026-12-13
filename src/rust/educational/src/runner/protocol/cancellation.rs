//! Cooperative, idempotent cancellation signal owned by the runner facade.

use std::sync::atomic::{AtomicBool, Ordering};

/// One shared cancellation signal observed only at explicit operation boundaries.
///
/// The source is intentionally not cloneable: callers share one identity through a reference or
/// [`std::sync::Arc`], so copying a value cannot silently create an unrelated signal.
#[derive(Debug)]
pub struct OrderedBatchCancellationSource {
    cancellation_requested: AtomicBool,
}

impl OrderedBatchCancellationSource {
    /// Creates one source whose cancellation has not been requested.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cancellation_requested: AtomicBool::new(false),
        }
    }

    /// Reports whether cancellation has been requested.
    #[must_use]
    pub fn is_cancellation_requested(&self) -> bool {
        self.cancellation_requested.load(Ordering::SeqCst)
    }

    fn request_cancellation(&self) -> bool {
        self.cancellation_requested.swap(true, Ordering::SeqCst)
    }
}

impl Default for OrderedBatchCancellationSource {
    fn default() -> Self {
        Self::new()
    }
}

/// Closed receipt distinguishing the first request from every idempotent repeat.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderedBatchCancellationReceipt {
    /// This call atomically changed the shared signal from not requested to requested.
    NewlyRequested,
    /// Cancellation was already requested before this call.
    AlreadyRequested,
}

impl OrderedBatchCancellationReceipt {
    /// Reports whether cancellation had already been requested before this call.
    #[must_use]
    pub const fn was_already_requested(self) -> bool {
        matches!(self, Self::AlreadyRequested)
    }

    /// Reports the guaranteed postcondition of every successful cancellation call.
    #[must_use]
    pub const fn is_cancellation_requested(self) -> bool {
        true
    }
}

/// Atomically and idempotently requests cancellation of work sharing `source`.
///
/// This operation only changes the cooperative signal. It does not execute batch items, interrupt
/// an item already running, publish a report, or modify any output transaction.
pub fn cancel(source: &OrderedBatchCancellationSource) -> OrderedBatchCancellationReceipt {
    if source.request_cancellation() {
        OrderedBatchCancellationReceipt::AlreadyRequested
    } else {
        OrderedBatchCancellationReceipt::NewlyRequested
    }
}
