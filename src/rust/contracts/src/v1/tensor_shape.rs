//! Immutable checked tensor shapes shared across backend-free concerns.

use core::fmt;

/// One semantic refusal while constructing a version-one tensor shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorShapeError {
    /// The tensor rank exceeds the version-one maximum.
    RankTooLarge {
        /// The rejected number of dimensions.
        rank: usize,
    },
    /// One non-scalar dimension is zero.
    ZeroDimension {
        /// The zero-based axis containing the zero dimension.
        axis: usize,
    },
    /// The checked product of dimensions does not fit in `u64`.
    ElementCountOverflow,
}

impl fmt::Display for TensorShapeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankTooLarge { rank } => {
                write!(
                    formatter,
                    "tensor rank {rank} exceeds the version-one maximum of 8"
                )
            }
            Self::ZeroDimension { axis } => {
                write!(formatter, "non-scalar tensor dimension {axis} is zero")
            }
            Self::ElementCountOverflow => {
                formatter.write_str("tensor shape element count overflows u64")
            }
        }
    }
}

impl std::error::Error for TensorShapeError {}

/// Immutable owned tensor shape with checked positive dimensions and element count.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorShape {
    dimensions: Box<[u64]>,
    element_count: u64,
}

impl TensorShape {
    /// Maximum tensor rank admitted by the version-one shape and layout contracts.
    pub const MAXIMUM_RANK: usize = 8;

    /// Validates and owns a tensor shape with at most eight positive dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`TensorShapeError`] when a dimension is zero, the rank exceeds eight, or the
    /// checked element count overflows unsigned 64-bit arithmetic.
    pub fn new(dimensions: &[u64]) -> Result<Self, TensorShapeError> {
        if dimensions.len() > Self::MAXIMUM_RANK {
            return Err(TensorShapeError::RankTooLarge {
                rank: dimensions.len(),
            });
        }
        let mut element_count = 1_u64;
        for (axis, dimension) in dimensions.iter().copied().enumerate() {
            if dimension == 0 {
                return Err(TensorShapeError::ZeroDimension { axis });
            }
            element_count = element_count
                .checked_mul(dimension)
                .ok_or(TensorShapeError::ElementCountOverflow)?;
        }
        Ok(Self {
            dimensions: dimensions.into(),
            element_count,
        })
    }

    /// Returns the immutable canonical dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Returns the checked product of all dimensions.
    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.element_count
    }

    /// Returns the tensor rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dimensions.len()
    }
}

#[cfg(test)]
mod when_a_tensor_shape_is_constructed {
    use super::TensorShape;

    #[test]
    fn should_retain_checked_dimensions_when_rank_is_nonzero() {
        // Given: a valid rank-two tensor shape.

        // When: the shared semantic shape is constructed.
        let observed = TensorShape::new(&[2, 3]);

        // Then: rank, dimensions, and checked element count are retained exactly.
        assert_eq!(observed.as_ref().map(TensorShape::rank), Ok(2));
        assert_eq!(
            observed.as_ref().map(TensorShape::dimensions),
            Ok([2, 3].as_slice())
        );
        assert_eq!(observed.as_ref().map(TensorShape::element_count), Ok(6));
    }

    #[test]
    fn should_use_one_element_when_tensor_is_scalar() {
        // Given: the empty dimension vector representing a scalar.

        // When: the shared semantic shape is constructed.
        let observed = TensorShape::new(&[]);

        // Then: rank zero has exactly one logical element.
        assert_eq!(observed.as_ref().map(TensorShape::rank), Ok(0));
        assert_eq!(observed.as_ref().map(TensorShape::element_count), Ok(1));
    }
}

#[cfg(test)]
mod when_an_invalid_tensor_shape_is_constructed {
    use super::{TensorShape, TensorShapeError};

    #[test]
    fn should_refuse_shape_when_rank_exceeds_version_one_limit() {
        // Given: nine nonzero dimensions.
        // When: shared shape construction validates the rank.
        let observed = TensorShape::new(&[1; 9]);

        // Then: construction reports the exact observed rank.
        assert_eq!(observed, Err(TensorShapeError::RankTooLarge { rank: 9 }));
    }

    #[test]
    fn should_refuse_shape_when_non_scalar_dimension_is_zero() {
        // Given: a rank-two shape with a zero second dimension.
        // When: shared shape construction validates dimensions in axis order.
        let observed = TensorShape::new(&[2, 0]);

        // Then: construction reports the exact zero-dimension axis.
        assert_eq!(observed, Err(TensorShapeError::ZeroDimension { axis: 1 }));
    }

    #[test]
    fn should_refuse_shape_when_element_count_overflows_unsigned_64_bits() {
        // Given: dimensions whose product exceeds u64.
        // When: shared shape construction multiplies with checked arithmetic.
        let observed = TensorShape::new(&[u64::MAX, 2]);

        // Then: construction reports element-count overflow.
        assert_eq!(observed, Err(TensorShapeError::ElementCountOverflow));
    }
}
