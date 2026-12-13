//! Protocol: request dispatch, execution resolution, ordered batches and cancellation.

pub(super) mod cancellation;
pub(super) mod configuration_admission;
pub(super) mod dispatch;
pub(super) mod dispatch_error;
#[cfg(test)]
pub(super) mod dispatch_test_support;
pub(super) mod execution_resolution;
pub(super) mod ordered_batch;
#[cfg(test)]
pub(super) mod when_cancellation_is_requested_tests;
#[cfg(test)]
pub(super) mod when_ordered_batch_is_run_tests;
#[cfg(test)]
pub(super) mod when_request_dispatch_is_exercised_tests;
#[cfg(test)]
pub(super) mod when_request_parsing_is_exercised_tests;
