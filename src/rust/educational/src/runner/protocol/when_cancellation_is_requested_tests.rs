use std::sync::{
    Arc, Barrier,
    atomic::{AtomicUsize, Ordering},
};

use super::super::{OrderedBatchCancellationReceipt, OrderedBatchCancellationSource, cancel};

#[test]
fn should_report_not_requested_when_cancellation_source_is_new() {
    // Given: one newly constructed cooperative cancellation source.
    let source = OrderedBatchCancellationSource::new();

    // When: its initial state is observed without requesting cancellation.
    let observed = source.is_cancellation_requested();

    // Then: work remains eligible to start at the next explicit boundary.
    assert!(!observed);
}

#[test]
fn should_request_cancellation_when_cancel_is_called_first_time() {
    // Given: one source that has not received a cancellation request.
    let source = OrderedBatchCancellationSource::new();

    // When: the runner cancellation operation changes the shared signal.
    let receipt = cancel(&source);

    // Then: the receipt and source expose the exact successful postcondition.
    assert_eq!(receipt, OrderedBatchCancellationReceipt::NewlyRequested);
    assert!(!receipt.was_already_requested());
    assert!(receipt.is_cancellation_requested());
    assert!(source.is_cancellation_requested());
}

#[test]
fn should_preserve_requested_state_when_cancel_is_repeated() {
    // Given: one source whose first cancellation request has completed.
    let source = OrderedBatchCancellationSource::new();
    let first = cancel(&source);

    // When: cancellation is requested repeatedly through the same source identity.
    let second = cancel(&source);
    let third = cancel(&source);

    // Then: every repeat is idempotent and the signal cannot return to false.
    assert_eq!(first, OrderedBatchCancellationReceipt::NewlyRequested);
    assert_eq!(second, OrderedBatchCancellationReceipt::AlreadyRequested);
    assert_eq!(third, OrderedBatchCancellationReceipt::AlreadyRequested);
    assert!(second.was_already_requested());
    assert!(third.is_cancellation_requested());
    assert!(source.is_cancellation_requested());
}

#[test]
fn should_elect_exactly_one_first_request_when_callers_cancel_concurrently() {
    // Given: 32 callers sharing one source and one simultaneous start boundary.
    const CALLER_COUNT: usize = 32;
    let source = Arc::new(OrderedBatchCancellationSource::new());
    let barrier = Arc::new(Barrier::new(CALLER_COUNT));
    let newly_requested = Arc::new(AtomicUsize::new(0));
    let already_requested = Arc::new(AtomicUsize::new(0));
    let workers = (0..CALLER_COUNT)
        .map(|_| {
            let source = Arc::clone(&source);
            let barrier = Arc::clone(&barrier);
            let newly_requested = Arc::clone(&newly_requested);
            let already_requested = Arc::clone(&already_requested);
            std::thread::spawn(move || {
                barrier.wait();
                match cancel(&source) {
                    OrderedBatchCancellationReceipt::NewlyRequested => {
                        newly_requested.fetch_add(1, Ordering::SeqCst);
                    }
                    OrderedBatchCancellationReceipt::AlreadyRequested => {
                        already_requested.fetch_add(1, Ordering::SeqCst);
                    }
                }
            })
        })
        .collect::<Vec<_>>();

    // When: every concurrent cancellation call completes.
    let mut all_joined = true;
    for worker in workers {
        all_joined &= worker.join().is_ok();
    }

    // Then: one caller performs the transition and every other caller observes idempotence.
    assert!(all_joined);
    assert_eq!(newly_requested.load(Ordering::SeqCst), 1);
    assert_eq!(already_requested.load(Ordering::SeqCst), CALLER_COUNT - 1);
    assert!(source.is_cancellation_requested());
}
