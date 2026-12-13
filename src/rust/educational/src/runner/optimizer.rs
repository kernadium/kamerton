//! Optimizer application (`apply-optimizer`) and the native optimizer composition.

pub(super) mod apply_application;
pub(super) mod apply_gradients;
pub(super) mod apply_request;
pub(super) mod apply_snapshot;
pub(super) mod apply_state;
pub(super) mod native_optimizer;
pub(super) mod native_optimizer_error;
pub(super) mod native_optimizer_gradients;
#[cfg(test)]
pub(super) mod native_optimizer_test_support;
pub(super) mod native_optimizer_transaction;
pub(super) mod optimizer_diagnostic_capture;
pub(super) mod optimizer_parameter_source;
pub(super) mod optimizer_phase_identity;
#[cfg(test)]
pub(super) mod when_native_optimizer_identity_is_bound_tests;
#[cfg(test)]
pub(super) mod when_native_optimizer_is_adopted_tests;
