//! Manual arithmetic-unattested CubeCL softmax-cross-entropy probes.

#[path = "softmax_cross_entropy/execution.rs"]
mod execution;
#[path = "softmax_cross_entropy/graph_loss.rs"]
mod graph_loss;
#[path = "softmax_cross_entropy/kernel.rs"]
mod kernel;

#[cfg(test)]
#[path = "softmax_cross_entropy/when_softmax_cross_entropy_is_exercised_tests.rs"]
mod when_softmax_cross_entropy_is_exercised_tests;

use kamerton_contracts::v1::TensorShape;

use crate::host_boundary::{
    HostTensorShape, RankTwoHostShape, require_count, validate_host_values,
};
use crate::{CubeClGraphError, CubeClGraphTensorRole};

pub use self::execution::{
    execute_softmax_cross_entropy_backward_unattested,
    execute_softmax_cross_entropy_forward_unattested,
};
pub(crate) use self::graph_loss::execute_graph_loss_deferred;

/// Exact borrowed canonical host inputs for one fp32 softmax-cross-entropy forward probe.
///
/// This boundary accepts canonical host slices only. It does not impersonate the complete
/// LAYOUT-001 descriptor or a device-resident graph input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftmaxCrossEntropyForwardHostRequest<'storage> {
    shape: RankTwoHostShape<'storage>,
    logits: &'storage [f32],
    class_index: &'storage [u32],
}

impl<'storage> SoftmaxCrossEntropyForwardHostRequest<'storage> {
    /// Validates ranks, batch agreement, exact extents, class range, and finite logits.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives any storage when admission fails.
    pub fn new(
        logits_shape: &'storage TensorShape,
        logits: &'storage [f32],
        class_index_shape: &TensorShape,
        class_index: &'storage [u32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = RankTwoHostShape::new(logits_shape, CubeClGraphTensorRole::Logits)?;
        validate_target(logits_shape, class_index_shape, class_index)?;
        require_count(
            CubeClGraphTensorRole::Logits,
            shape.element_count(),
            logits.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::Logits, logits)?;
        Ok(Self {
            shape,
            logits,
            class_index,
        })
    }

    /// Returns the borrowed shared logits shape.
    #[must_use]
    pub const fn logits_shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated borrowed logits.
    #[must_use]
    pub const fn logits(&self) -> &[f32] {
        self.logits
    }

    /// Returns the validated borrowed unsigned class indices.
    #[must_use]
    pub const fn class_index(&self) -> &[u32] {
        self.class_index
    }
}

/// Exact borrowed canonical host inputs for one fp32 softmax-cross-entropy backward probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftmaxCrossEntropyBackwardHostRequest<'storage> {
    class_index_batch_size: usize,
    class_index: &'storage [u32],
    loss_gradient: f32,
}

impl<'storage> SoftmaxCrossEntropyBackwardHostRequest<'storage> {
    /// Validates the class-index rank and extent plus the finite rank-zero scalar value.
    ///
    /// Batch agreement and class range are checked against the exact retained forward state before
    /// any cache entry or runtime state is touched.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives any storage when admission fails.
    pub fn new(
        class_index_shape: &TensorShape,
        class_index: &'storage [u32],
        loss_gradient: f32,
    ) -> Result<Self, CubeClGraphError> {
        let class_index_batch_size = class_index_batch_size(class_index_shape, class_index.len())?;
        validate_host_values(
            CubeClGraphTensorRole::LossGradient,
            core::slice::from_ref(&loss_gradient),
        )?;
        Ok(Self {
            class_index_batch_size,
            class_index,
            loss_gradient,
        })
    }

    /// Returns the validated borrowed unsigned class indices.
    #[must_use]
    pub const fn class_index(&self) -> &[u32] {
        self.class_index
    }

    /// Returns the arbitrary finite rank-zero upstream derivative.
    #[must_use]
    pub const fn loss_gradient(&self) -> f32 {
        self.loss_gradient
    }
}

/// Fresh forward outputs plus a narrow host-owned one-use probability state.
///
/// Rust ownership prevents probability substitution and the state is consumed only after a
/// successful backward result. It is not the final graph cache: it carries no generation, batch,
/// or invocation authentication and its values are reuploaded for backward execution.
#[derive(Debug)]
pub struct SoftmaxCrossEntropyForwardResult {
    logits_shape: TensorShape,
    dimensions: SoftmaxDimensions,
    loss: f32,
    softmax_probability: Vec<f32>,
    probability_available: bool,
}

impl SoftmaxCrossEntropyForwardResult {
    /// Returns the fresh cloned logits/probability shape.
    #[must_use]
    pub const fn logits_shape(&self) -> &TensorShape {
        &self.logits_shape
    }

    /// Returns the fresh owned rank-zero fp32 batch-mean loss.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }

    /// Returns the fresh canonical row-major probability values.
    #[must_use]
    pub fn softmax_probability(&self) -> &[f32] {
        &self.softmax_probability
    }

    /// Reports whether this host-only probability state remains available for one backward call.
    #[must_use]
    pub const fn probability_is_available(&self) -> bool {
        self.probability_available
    }
}

/// Fresh canonical row-major logits gradient from one backward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftmaxCrossEntropyBackwardResult {
    logits_shape: TensorShape,
    logits_gradient: Vec<f32>,
}

impl SoftmaxCrossEntropyBackwardResult {
    /// Returns the forward logits shape cloned into this fresh result.
    #[must_use]
    pub const fn logits_shape(&self) -> &TensorShape {
        &self.logits_shape
    }

    /// Returns the fresh logits gradient.
    #[must_use]
    pub fn logits_gradient(&self) -> &[f32] {
        &self.logits_gradient
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SoftmaxDimensions {
    batch_size: usize,
    output_width: usize,
    element_count: usize,
}

impl SoftmaxDimensions {
    const fn from_shape(shape: RankTwoHostShape<'_>) -> Self {
        Self {
            batch_size: shape.batch_size(),
            output_width: shape.feature_width(),
            element_count: shape.element_count(),
        }
    }

    const fn matrix(self) -> [usize; 2] {
        [self.batch_size, self.output_width]
    }
}

/// Validates target shape/range without materializing finite device logits.
pub(crate) fn validate_target(
    logits_shape: &TensorShape,
    class_index_shape: &TensorShape,
    class_index: &[u32],
) -> Result<(), CubeClGraphError> {
    let shape = RankTwoHostShape::new(logits_shape, CubeClGraphTensorRole::Logits)?;
    let batch = class_index_batch_size(class_index_shape, class_index.len())?;
    require_softmax_batch_size(shape.batch_size(), batch)?;
    validate_class_indices(class_index, shape.feature_width())
}

fn class_index_batch_size(
    shape: &TensorShape,
    value_count: usize,
) -> Result<usize, CubeClGraphError> {
    let role = CubeClGraphTensorRole::ClassIndex;
    let host_shape = HostTensorShape::new(shape, role)?;
    if host_shape.dimensions().len() != 1 {
        return Err(CubeClGraphError::InvalidRank {
            role,
            expected: 1,
            actual: host_shape.dimensions().len(),
        });
    }
    require_count(role, host_shape.element_count(), value_count)?;
    Ok(host_shape.dimensions()[0])
}

fn require_softmax_batch_size(
    score_batch_size: usize,
    class_index_batch_size: usize,
) -> Result<(), CubeClGraphError> {
    if score_batch_size != class_index_batch_size {
        return Err(CubeClGraphError::SoftmaxBatchSizeMismatch {
            score_batch_size,
            class_index_batch_size,
        });
    }
    Ok(())
}

fn validate_class_indices(
    class_index: &[u32],
    output_width: usize,
) -> Result<(), CubeClGraphError> {
    for (batch_index, selected_class) in class_index.iter().copied().enumerate() {
        if usize::try_from(selected_class).map_or(true, |value| value >= output_width) {
            return Err(CubeClGraphError::ClassIndexOutOfRange {
                batch_index,
                class_index: selected_class,
                output_width,
            });
        }
    }
    Ok(())
}
