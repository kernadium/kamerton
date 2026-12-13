//! Project-owned CubeCL kernels for softmax-cross-entropy forward and backward.

#[path = "kernel/backward.rs"]
mod backward;
#[path = "kernel/forward.rs"]
mod forward;
#[path = "kernel/selected.rs"]
mod selected;

pub(super) use selected::gather_selected_logit;

pub(super) use backward::{
    launch_centered_probability, launch_logits_gradient, launch_mean_gradient,
};
pub(super) use forward::{
    launch_denominator, launch_exponential, launch_first_maximum_column, launch_log_denominator,
    launch_loss, launch_non_maximum_exponential, launch_non_maximum_sum, launch_probability,
    launch_row_loss, launch_row_maximum, launch_selected_logit_delta, launch_shifted_logit,
};
