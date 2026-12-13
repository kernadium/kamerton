//! Test-only receipts at actual prediction/state payload materialization sites.

use kamerton_device_support::transfer_observation;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Counts {
    pub(crate) predictions: usize,
    pub(crate) parameters: usize,
    pub(crate) optimizer: usize,
    pub(crate) scalar_losses: usize,
    pub(crate) host_uploads: usize,
}

pub(crate) fn take() -> Counts {
    let counts = transfer_observation::take();
    Counts {
        predictions: counts.graph_payloads,
        parameters: counts.parameter_payloads,
        optimizer: counts.optimizer_payloads,
        scalar_losses: counts.scalar_losses,
        host_uploads: counts.host_uploads,
    }
}

pub(crate) fn prediction() {
    transfer_observation::record_graph_payload();
}
pub(crate) fn parameter() {
    transfer_observation::record_parameter_payload();
}
pub(crate) fn optimizer() {
    transfer_observation::record_optimizer_payload();
}
pub(crate) fn scalar_loss() {
    transfer_observation::record_scalar_loss();
}
pub(crate) fn host_upload() {
    transfer_observation::record_host_upload();
}
