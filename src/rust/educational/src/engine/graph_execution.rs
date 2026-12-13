//! Graph execution: forward, loss and backward over the kernels, with their retained state.

pub(super) mod graph_backward;
pub(super) mod graph_forward;
pub(super) mod graph_forward_binding;
pub(super) mod graph_loss;
pub(super) mod graph_state;
#[cfg(test)]
pub(super) mod graph_test_support;
#[cfg(test)]
pub(super) mod when_graph_backward_is_executed_tests;
#[cfg(test)]
pub(super) mod when_graph_forward_is_executed_tests;
