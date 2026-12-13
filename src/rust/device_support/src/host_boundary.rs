//! Shared host-boundary shape, extent, and finiteness validation for Burn and CubeCL probes.

use kamerton_contracts::v1::TensorShape;

/// Engine-specific tensor role and error constructors required by shared host-boundary validators.
pub trait HostBoundaryRole: Copy {
    /// Engine graph error produced when a host boundary check refuses an input.
    type Error;

    /// Constructs a rank mismatch error for `self`.
    fn invalid_rank(self, expected: usize, actual: usize) -> Self::Error;

    /// Constructs a host-dimension overflow error for `self`.
    fn host_dimension_out_of_range(self, dimension: u64) -> Self::Error;

    /// Constructs a host-element-count overflow error for `self`.
    fn host_element_count_out_of_range(self, element_count: u64) -> Self::Error;

    /// Constructs an element-count mismatch error for `self`.
    fn element_count_mismatch(self, expected: usize, actual: usize) -> Self::Error;

    /// Constructs a nonfinite host-input error for `self` at canonical element `index`.
    fn non_finite_host_input(self, index: usize) -> Self::Error;
}

/// Checked host representation of one shared tensor shape of any admitted rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostTensorShape<'shape> {
    shared: &'shape TensorShape,
    dimensions: [usize; TensorShape::MAXIMUM_RANK],
    rank: usize,
    element_count: usize,
}

impl<'shape> HostTensorShape<'shape> {
    /// Validates that every axis dimension and total element count fit in `usize`.
    ///
    /// # Errors
    ///
    /// Returns `role`'s engine error when any dimension or the total element count overflows
    /// `usize`.
    pub fn new<Role: HostBoundaryRole>(
        shared: &'shape TensorShape,
        role: Role,
    ) -> Result<Self, Role::Error> {
        let mut dimensions = [0; TensorShape::MAXIMUM_RANK];
        for (axis, dimension) in shared.dimensions().iter().copied().enumerate() {
            dimensions[axis] = host_dimension(role, dimension)?;
        }
        let element_count = usize::try_from(shared.element_count())
            .map_err(|_| role.host_element_count_out_of_range(shared.element_count()))?;
        Ok(Self {
            shared,
            dimensions,
            rank: shared.rank(),
            element_count,
        })
    }

    /// Returns the borrowed shared semantic shape.
    #[must_use]
    pub const fn shared(self) -> &'shape TensorShape {
        self.shared
    }

    /// Returns the checked host axis dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions[..self.rank]
    }

    /// Returns the checked total element count.
    #[must_use]
    pub const fn element_count(self) -> usize {
        self.element_count
    }
}

/// Checked host representation of one shared rank-two tensor shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RankTwoHostShape<'shape> {
    shared: &'shape TensorShape,
    batch_size: usize,
    feature_width: usize,
    element_count: usize,
}

impl<'shape> RankTwoHostShape<'shape> {
    /// Validates that `shared` has rank two and fits in `usize`.
    ///
    /// # Errors
    ///
    /// Returns `role`'s engine error when `shared` is not rank two or overflows `usize`.
    pub fn new<Role: HostBoundaryRole>(
        shared: &'shape TensorShape,
        role: Role,
    ) -> Result<Self, Role::Error> {
        if shared.rank() != 2 {
            return Err(role.invalid_rank(2, shared.rank()));
        }
        let generic = HostTensorShape::new(shared, role)?;
        let dimensions = generic.dimensions();
        Ok(Self {
            shared,
            batch_size: dimensions[0],
            feature_width: dimensions[1],
            element_count: generic.element_count(),
        })
    }

    /// Returns the borrowed shared semantic shape.
    #[must_use]
    pub const fn shared(self) -> &'shape TensorShape {
        self.shared
    }

    /// Returns the checked leading batch dimension.
    #[must_use]
    pub const fn batch_size(self) -> usize {
        self.batch_size
    }

    /// Returns the checked trailing feature dimension.
    #[must_use]
    pub const fn feature_width(self) -> usize {
        self.feature_width
    }

    /// Returns the checked total element count.
    #[must_use]
    pub const fn element_count(self) -> usize {
        self.element_count
    }

    /// Returns `[batch_size, feature_width]`.
    #[must_use]
    pub const fn matrix_dimensions(self) -> [usize; 2] {
        [self.batch_size, self.feature_width]
    }
}

/// Verifies that `actual` equals `expected` for `role`.
///
/// # Errors
///
/// Returns `role`'s element-count mismatch error when `actual != expected`.
pub fn require_count<Role: HostBoundaryRole>(
    role: Role,
    expected: usize,
    actual: usize,
) -> Result<(), Role::Error> {
    if actual != expected {
        return Err(role.element_count_mismatch(expected, actual));
    }
    Ok(())
}

/// Verifies that every binary32 host value in `values` is finite.
///
/// # Errors
///
/// Returns `role`'s nonfinite host-input error naming the first nonfinite index.
pub fn validate_host_values<Role: HostBoundaryRole>(
    role: Role,
    values: &[f32],
) -> Result<(), Role::Error> {
    if let Some(index) = first_nonfinite(values) {
        return Err(role.non_finite_host_input(index));
    }
    Ok(())
}

/// Returns the first canonical index of a nonfinite binary32 value, if any.
#[must_use]
pub fn first_nonfinite(values: &[f32]) -> Option<usize> {
    values.iter().position(|value| !value.is_finite())
}

/// Converts one shared contract dimension into a host `usize`.
///
/// # Errors
///
/// Returns `role`'s host-dimension overflow error when `dimension` does not fit in `usize`.
pub fn host_dimension<Role: HostBoundaryRole>(
    role: Role,
    dimension: u64,
) -> Result<usize, Role::Error> {
    usize::try_from(dimension).map_err(|_| role.host_dimension_out_of_range(dimension))
}

#[cfg(test)]
mod when_host_boundary_is_validated_tests {
    use super::*;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum TestRole {
        Input,
    }

    #[derive(Debug, Eq, PartialEq)]
    enum TestError {
        InvalidRank(TestRole, usize, usize),
        Dimension(TestRole, u64),
        ElementCount(TestRole, u64),
        CountMismatch(TestRole, usize, usize),
        NonFinite(TestRole, usize),
    }

    impl HostBoundaryRole for TestRole {
        type Error = TestError;

        fn invalid_rank(self, expected: usize, actual: usize) -> Self::Error {
            TestError::InvalidRank(self, expected, actual)
        }

        fn host_dimension_out_of_range(self, dimension: u64) -> Self::Error {
            TestError::Dimension(self, dimension)
        }

        fn host_element_count_out_of_range(self, element_count: u64) -> Self::Error {
            TestError::ElementCount(self, element_count)
        }

        fn element_count_mismatch(self, expected: usize, actual: usize) -> Self::Error {
            TestError::CountMismatch(self, expected, actual)
        }

        fn non_finite_host_input(self, index: usize) -> Self::Error {
            TestError::NonFinite(self, index)
        }
    }

    #[test]
    fn should_validate_arbitrary_and_rank_two_host_shapes() -> Result<(), String> {
        // Given: a valid rank-two shape and a non-rank-two shape.
        let matrix = TensorShape::new(&[3, 4]).map_err(|error| format!("{error:?}"))?;
        let vector = TensorShape::new(&[5]).map_err(|error| format!("{error:?}"))?;
        // When: validated as general and rank-two host shapes.
        let host =
            HostTensorShape::new(&matrix, TestRole::Input).map_err(|error| format!("{error:?}"))?;
        let rank_two = RankTwoHostShape::new(&matrix, TestRole::Input)
            .map_err(|error| format!("{error:?}"))?;
        let refused = RankTwoHostShape::new(&vector, TestRole::Input);
        // Then: extents match and non-rank-two shapes fail closed with exact rank details.
        assert_eq!(host.shared(), &matrix);
        assert_eq!(host.dimensions(), &[3, 4]);
        assert_eq!(host.element_count(), 12);
        assert_eq!(rank_two.shared(), &matrix);
        assert_eq!(rank_two.batch_size(), 3);
        assert_eq!(rank_two.feature_width(), 4);
        assert_eq!(rank_two.element_count(), 12);
        assert_eq!(rank_two.matrix_dimensions(), [3, 4]);
        assert_eq!(refused, Err(TestError::InvalidRank(TestRole::Input, 2, 1)));
        Ok(())
    }

    #[test]
    fn should_validate_counts_host_dimensions_and_finite_values() {
        // Given: matching and mismatching counts plus finite and nonfinite slices.
        let finite_values = [1.0, -0.0];
        let nonfinite_values = [1.0, f32::INFINITY, f32::NAN];
        // When: counts, host dimensions, and slice finiteness are checked.
        let exact_count = require_count(TestRole::Input, 4, 4);
        let bad_count = require_count(TestRole::Input, 4, 3);
        let dimension = host_dimension(TestRole::Input, 7);
        let finite_check = validate_host_values(TestRole::Input, &finite_values);
        let nonfinite_index = first_nonfinite(&[1.0, 2.0]);
        let nonfinite_check = validate_host_values(TestRole::Input, &nonfinite_values);
        // Then: valid inputs pass and invalid inputs report exact refusal details.
        assert_eq!(exact_count, Ok(()));
        assert_eq!(
            bad_count,
            Err(TestError::CountMismatch(TestRole::Input, 4, 3))
        );
        assert_eq!(dimension, Ok(7));
        assert_eq!(finite_check, Ok(()));
        assert_eq!(nonfinite_index, None);
        assert_eq!(
            nonfinite_check,
            Err(TestError::NonFinite(TestRole::Input, 1))
        );
    }
}
