//! Test-only observations at the actual graph/state payload readback and upload sites.
//! Thread-local counters isolate concurrent CPU tests; scalar losses and status words are allowed.

use kamerton_device_support::transfer_observation;

pub(crate) type Counts = transfer_observation::TransferObservationCounts;

pub(crate) fn take() -> Counts {
    transfer_observation::take()
}

pub(crate) fn graph(stage: crate::CubeClGraphStage) {
    if matches!(
        stage,
        crate::CubeClGraphStage::MeanSquaredErrorLoss
            | crate::CubeClGraphStage::SoftmaxCrossEntropyLoss
    ) {
        transfer_observation::record_scalar_loss();
    } else {
        transfer_observation::record_graph_payload();
    }
}

pub(crate) fn parameter() {
    transfer_observation::record_parameter_payload();
}

pub(crate) fn optimizer() {
    transfer_observation::record_optimizer_payload();
}

pub(crate) fn host_upload() {
    transfer_observation::record_host_upload();
}
