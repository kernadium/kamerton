//! Manual educational graph kernels over checked typed tensor views.
//!
//! Each operation keeps its forward, backward and tests in one module folder below `kernels/`,
//! named for the operation.

// Shared kernel mechanics: storage representations, refusals, profiles and tensor addressing.
mod error;
mod execution_profile;
#[cfg(test)]
mod kernel_test_support;
mod storage;
mod tensor_mechanics;
#[cfg(test)]
mod when_operator_errors_are_reported_tests;

pub(crate) mod activation_cache;

mod dense;

// Matrix multiplication and the bias-free projection reverse.
mod matrix_multiplication;

mod rms_norm;

mod swiglu;

mod residual;

mod loss;

// Dtype conversion.
mod dtype_conversion;

pub use activation_cache::activation_cache_port::{ActivationCacheInvocation, ActivationCachePort};
pub use dense::dense_backward::{DenseBackwardResult, dense_backward};
pub(crate) use dense::dense_forward::dense_forward_raw;
pub use dense::dense_forward::{DenseForwardResult, dense_forward};
pub use dtype_conversion::dtype_conversion;
pub use error::OperatorError;
pub use execution_profile::EducationalExecutionProfile;
pub use loss::mean_squared_error_backward::mean_squared_error_backward;
pub(crate) use loss::mean_squared_error_backward::mean_squared_error_backward_raw;
pub use loss::mean_squared_error_forward::mean_squared_error_forward;
pub(crate) use loss::mean_squared_error_forward::mean_squared_error_forward_raw;
pub use loss::softmax_cross_entropy_backward::softmax_cross_entropy_backward;
pub(crate) use loss::softmax_cross_entropy_backward::softmax_cross_entropy_backward_raw;
pub(crate) use loss::softmax_cross_entropy_forward::softmax_cross_entropy_forward_raw;
pub use loss::softmax_cross_entropy_forward::{
    SoftmaxCrossEntropyForwardResult, softmax_cross_entropy_forward,
};
pub(crate) use matrix_multiplication::matrix_backward::matrix_backward;
pub use matrix_multiplication::{
    DIRECT_EXECUTION, MatrixMultiplicationResult, matrix_multiplication,
};
pub use residual::residual_backward::{ResidualBackwardResult, residual_backward};
pub use residual::residual_forward::residual_forward;
pub use rms_norm::rms_norm_backward::{RmsNormBackwardResult, rms_norm_backward};
pub(crate) use rms_norm::rms_norm_forward::rms_norm_forward_raw;
pub use rms_norm::rms_norm_forward::{RmsNormForwardResult, rms_norm_forward};
pub use storage::KernelStorage;
pub use swiglu::silu_backward::silu_backward;
pub use swiglu::silu_forward::silu_forward;
pub use swiglu::swiglu_backward::{SwiGluBackwardResult, swiglu_backward};
pub use swiglu::swiglu_forward::swiglu_forward;
pub(crate) use swiglu::swiglu_forward::swiglu_forward_raw;
