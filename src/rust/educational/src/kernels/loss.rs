//! Loss: mean squared error and softmax cross entropy.

pub(super) mod mean_squared_error_backward;
pub(super) mod mean_squared_error_forward;
pub(super) mod softmax_cross_entropy_backward;
pub(super) mod softmax_cross_entropy_contract;
pub(super) mod softmax_cross_entropy_forward;
#[cfg(test)]
pub(super) mod when_mean_squared_error_is_evaluated_tests;
#[cfg(test)]
pub(super) mod when_softmax_cross_entropy_backward_is_evaluated_tests;
#[cfg(test)]
pub(super) mod when_softmax_cross_entropy_forward_is_evaluated_tests;
