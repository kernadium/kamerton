//! SwiGLU and its SiLU gate.

pub(super) mod silu_backward;
pub(super) mod silu_forward;
pub(super) mod stable_sigmoid;
pub(super) mod swiglu_backward;
pub(super) mod swiglu_forward;
#[cfg(test)]
pub(super) mod when_silu_is_evaluated_tests;
#[cfg(test)]
pub(super) mod when_swiglu_is_evaluated_tests;
