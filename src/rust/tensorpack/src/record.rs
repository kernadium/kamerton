//! Owned backend-free canonical dense row-major tensor record.

use kamerton_contracts::v1::{ElementDataType, TensorShape, TensorShapeError};

use super::{TensorName, TensorPackError};

/// One immutable `TensorPack` value with a validated shape-to-payload extent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorRecord {
    name: TensorName,
    data_type: ElementDataType,
    shape: TensorShape,
    payload: Vec<u8>,
}

impl TensorRecord {
    /// Validates and takes ownership of one dense row-major tensor value.
    ///
    /// # Errors
    ///
    /// Returns [`TensorPackError`] when rank, dimensions, checked counts, or payload extent do not
    /// satisfy TENSORPACK-001.
    pub fn new(
        name: TensorName,
        data_type: ElementDataType,
        dimensions: Vec<u64>,
        payload: Vec<u8>,
    ) -> Result<Self, TensorPackError> {
        let shape = TensorShape::new(&dimensions).map_err(map_tensor_shape_error)?;
        let expected = shape
            .element_count()
            .checked_mul(data_type.byte_count())
            .ok_or(TensorPackError::PayloadByteCountOverflow)?;
        let actual =
            u64::try_from(payload.len()).map_err(|_| TensorPackError::PayloadByteCountOverflow)?;
        if actual != expected {
            return Err(TensorPackError::PayloadByteCountMismatch { expected, actual });
        }
        Ok(Self {
            name,
            data_type,
            shape,
            payload,
        })
    }

    /// Returns the canonical tensor name.
    #[must_use]
    pub const fn name(&self) -> &TensorName {
        &self.name
    }

    /// Returns the exact element data type.
    #[must_use]
    pub const fn data_type(&self) -> ElementDataType {
        self.data_type
    }

    /// Returns the immutable shape dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        self.shape.dimensions()
    }

    /// Returns the shared immutable semantic tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the checked logical element count.
    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.shape.element_count()
    }

    /// Returns the exact owned payload bytes.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

const fn map_tensor_shape_error(error: TensorShapeError) -> TensorPackError {
    match error {
        TensorShapeError::RankTooLarge { rank } => TensorPackError::RankTooLarge { rank },
        TensorShapeError::ZeroDimension { axis } => TensorPackError::ZeroDimension { axis },
        TensorShapeError::ElementCountOverflow => TensorPackError::ElementCountOverflow,
    }
}

#[cfg(test)]
mod when_a_tensor_record_is_constructed {
    use kamerton_contracts::v1::ElementDataType;

    use super::{TensorName, TensorRecord};

    #[test]
    fn should_retain_owned_value_when_shape_and_payload_extent_match() {
        // Given: a canonical rank-two unsigned-byte tensor value.
        let name = TensorName::parse("blocks.00000000.first_moment");

        // When: the record validates and takes ownership of shape and payload.
        let observed = name.and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned8, vec![2, 3], vec![0; 6])
        });

        // Then: every retained value and checked count matches the input.
        assert_eq!(
            observed.as_ref().map(|record| record.name().as_str()),
            Ok("blocks.00000000.first_moment")
        );
        assert_eq!(
            observed.as_ref().map(TensorRecord::data_type),
            Ok(ElementDataType::Unsigned8)
        );
        assert_eq!(
            observed.as_ref().map(TensorRecord::dimensions),
            Ok([2, 3].as_slice())
        );
        assert_eq!(observed.as_ref().map(TensorRecord::element_count), Ok(6));
        assert_eq!(
            observed.as_ref().map(TensorRecord::payload),
            Ok([0; 6].as_slice())
        );
    }

    #[test]
    fn should_use_one_element_when_tensor_is_scalar() {
        // Given: a canonical rank-zero binary64 scalar payload.
        let name = TensorName::parse("loss");

        // When: the scalar record is constructed.
        let observed = name.and_then(|name| {
            TensorRecord::new(name, ElementDataType::Binary64, vec![], vec![0; 8])
        });

        // Then: rank zero has exactly one logical element.
        assert_eq!(observed.as_ref().map(TensorRecord::element_count), Ok(1));
    }
}

#[cfg(test)]
mod when_an_invalid_tensor_record_is_constructed {
    use kamerton_contracts::v1::ElementDataType;

    use super::{TensorName, TensorPackError, TensorRecord};

    #[test]
    fn should_refuse_record_when_rank_exceeds_version_one_limit() {
        // Given: a canonical name and nine nonzero dimensions.
        // When: record construction validates the rank before count arithmetic.
        let observed = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned8, vec![1; 9], vec![0])
        });

        // Then: construction reports the observed rank.
        assert_eq!(observed, Err(TensorPackError::RankTooLarge { rank: 9 }));
    }

    #[test]
    fn should_refuse_record_when_non_scalar_dimension_is_zero() {
        // Given: a canonical name and a rank-two shape with a zero second dimension.
        // When: record construction validates dimensions in axis order.
        let observed = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned8, vec![2, 0], vec![])
        });

        // Then: construction reports the exact zero-dimension axis.
        assert_eq!(observed, Err(TensorPackError::ZeroDimension { axis: 1 }));
    }

    #[test]
    fn should_refuse_record_when_element_count_overflows_unsigned_64_bits() {
        // Given: a canonical name and dimensions whose product exceeds u64.
        // When: record construction multiplies dimensions with checked arithmetic.
        let observed = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned8, vec![u64::MAX, 2], vec![])
        });

        // Then: construction reports element-count overflow without allocating output.
        assert_eq!(observed, Err(TensorPackError::ElementCountOverflow));
    }

    #[test]
    fn should_refuse_record_when_payload_byte_count_overflows_unsigned_64_bits() {
        // Given: one maximum element count paired with an eight-byte data type.
        // When: record construction computes the required payload extent.
        let observed = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(name, ElementDataType::Unsigned64, vec![u64::MAX], vec![])
        });

        // Then: construction reports payload-byte-count overflow.
        assert_eq!(observed, Err(TensorPackError::PayloadByteCountOverflow));
    }

    #[test]
    fn should_refuse_record_when_payload_extent_does_not_match_shape_and_data_type() {
        // Given: a two-element binary32 tensor with only four payload bytes.
        // When: record construction compares supplied and required payload extents.
        let observed = TensorName::parse("a").and_then(|name| {
            TensorRecord::new(name, ElementDataType::Binary32, vec![2], vec![0; 4])
        });

        // Then: construction reports both exact byte counts.
        assert_eq!(
            observed,
            Err(TensorPackError::PayloadByteCountMismatch {
                expected: 8,
                actual: 4,
            })
        );
    }
}
