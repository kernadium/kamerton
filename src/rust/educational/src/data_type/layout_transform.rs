//! Immutable normalized layout-transform provenance for admitted tensor views.

use kamerton_contracts::v1::TensorShape;

use super::TensorViewError;

/// One LAYOUT-001 source-axis permutation and positive logical-axis step vector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalizedLayoutTransform {
    source_axis_for_logical_axis: Box<[u8]>,
    step_elements: Box<[u64]>,
}

impl NormalizedLayoutTransform {
    /// Validates and owns an exact source-axis permutation and positive step vector.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when the field ranks differ, the source axes are not an exact
    /// permutation, or any step is zero.
    pub fn new(
        source_axis_for_logical_axis: &[u8],
        step_elements: &[u64],
    ) -> Result<Self, TensorViewError> {
        if source_axis_for_logical_axis.len() != step_elements.len()
            || source_axis_for_logical_axis.len() > TensorShape::MAXIMUM_RANK
        {
            return Err(TensorViewError::RankMismatch);
        }
        validate_permutation(source_axis_for_logical_axis)?;
        if step_elements.contains(&0) {
            return Err(TensorViewError::ZeroTransformStep);
        }
        Ok(Self {
            source_axis_for_logical_axis: source_axis_for_logical_axis.into(),
            step_elements: step_elements.into(),
        })
    }

    /// Constructs the identity transform for one checked tensor rank.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError::ExtentOverflow`] if the native rank cannot be represented by
    /// the contract's unsigned eight-bit axis identifiers.
    pub fn identity(rank: usize) -> Result<Self, TensorViewError> {
        if rank > TensorShape::MAXIMUM_RANK {
            return Err(TensorViewError::RankMismatch);
        }
        let mut axes = Vec::new();
        axes.try_reserve_exact(rank)
            .map_err(|_| TensorViewError::AllocationFailed)?;
        for axis in 0..rank {
            axes.push(u8::try_from(axis).map_err(|_| TensorViewError::ExtentOverflow)?);
        }
        let steps = vec![1_u64; rank];
        Self::new(&axes, &steps)
    }

    /// Returns source axes in logical-axis order.
    #[must_use]
    pub fn source_axis_for_logical_axis(&self) -> &[u8] {
        &self.source_axis_for_logical_axis
    }

    /// Returns positive step sizes in logical-axis order.
    #[must_use]
    pub fn step_elements(&self) -> &[u64] {
        &self.step_elements
    }

    /// Returns whether both retained vectors encode the identity transform.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.source_axis_for_logical_axis
            .iter()
            .enumerate()
            .zip(self.step_elements())
            .all(|((axis, source_axis), step)| usize::from(*source_axis) == axis && *step == 1)
    }

    /// Returns whether the source-axis vector is a nonidentity permutation.
    #[must_use]
    pub fn has_nonidentity_permutation(&self) -> bool {
        self.source_axis_for_logical_axis
            .iter()
            .enumerate()
            .any(|(axis, source_axis)| usize::from(*source_axis) != axis)
    }
}

pub(super) fn validate_permutation(axes: &[u8]) -> Result<(), TensorViewError> {
    let mut seen = vec![false; axes.len()];
    for axis in axes {
        let native_axis = usize::from(*axis);
        let Some(was_seen) = seen.get_mut(native_axis) else {
            return Err(TensorViewError::InvalidPermutation);
        };
        if *was_seen {
            return Err(TensorViewError::InvalidPermutation);
        }
        *was_seen = true;
    }
    Ok(())
}

#[cfg(test)]
mod when_layout_transform_is_validated {
    use super::NormalizedLayoutTransform;
    use crate::data_type::TensorViewError;

    #[test]
    fn should_reject_when_transform_source_axes_repeat() {
        // Given: a rank-two source-axis vector that repeats axis zero.
        let source_axes = [0, 0];

        // When: normalized transform construction validates the permutation.
        let observed = NormalizedLayoutTransform::new(&source_axes, &[1, 1]);

        // Then: the repeated source axis is refused explicitly.
        assert_eq!(observed, Err(TensorViewError::InvalidPermutation));
    }

    #[test]
    fn should_reject_when_transform_step_is_zero() {
        // Given: an exact rank-two permutation with one forbidden zero step.
        let steps = [1, 0];

        // When: normalized transform construction validates positive steps.
        let observed = NormalizedLayoutTransform::new(&[0, 1], &steps);

        // Then: the zero step is refused explicitly.
        assert_eq!(observed, Err(TensorViewError::ZeroTransformStep));
    }
}
