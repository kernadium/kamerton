//! Shared thread-local payload-readback and host-upload observation counter for Burn and CubeCL tests.

use std::cell::Cell;

/// Observed counts of device-to-host payload readbacks and host-to-device uploads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TransferObservationCounts {
    /// Non-scalar forward/graph prediction payload readbacks.
    pub graph_payloads: usize,
    /// Parameter checkpoint payload readbacks.
    pub parameter_payloads: usize,
    /// Optimizer state payload readbacks.
    pub optimizer_payloads: usize,
    /// Scalar loss readbacks.
    pub scalar_losses: usize,
    /// Host-to-device tensor uploads.
    pub host_uploads: usize,
}

thread_local! {
    static COUNTS: Cell<TransferObservationCounts> = const { Cell::new(TransferObservationCounts {
        graph_payloads: 0,
        parameter_payloads: 0,
        optimizer_payloads: 0,
        scalar_losses: 0,
        host_uploads: 0,
    }) };
}

/// Returns and resets the current thread's transfer observation counts.
#[must_use]
pub fn take() -> TransferObservationCounts {
    COUNTS.with(Cell::take)
}

/// Records one non-scalar graph/prediction payload readback.
pub fn record_graph_payload() {
    record(|counts| counts.graph_payloads += 1);
}

/// Records one parameter payload readback.
pub fn record_parameter_payload() {
    record(|counts| counts.parameter_payloads += 1);
}

/// Records one optimizer state payload readback.
pub fn record_optimizer_payload() {
    record(|counts| counts.optimizer_payloads += 1);
}

/// Records one scalar loss readback.
pub fn record_scalar_loss() {
    record(|counts| counts.scalar_losses += 1);
}

/// Records one host-to-device upload.
pub fn record_host_upload() {
    record(|counts| counts.host_uploads += 1);
}

fn record(mutate: impl FnOnce(&mut TransferObservationCounts)) {
    COUNTS.with(|cell| {
        let mut counts = cell.get();
        mutate(&mut counts);
        cell.set(counts);
    });
}
