//! Shared dtype-conversion DTOs and route validation for Burn and CubeCL host probes.

use kamerton_contracts::v1::{ElementDataType, TensorShape};

/// One frozen source storage representation accepted by a device-engine host probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DTypeConversionSource<'storage, BFloat16> {
    /// Borrowed IEEE binary32 physical storage.
    Binary32(&'storage [f32]),
    /// Borrowed bfloat16 physical storage with exact retained bits.
    BFloat16(&'storage [BFloat16]),
}

impl<BFloat16: Copy> DTypeConversionSource<'_, BFloat16> {
    /// Returns the exact semantic source dtype.
    #[must_use]
    pub const fn data_type(self) -> ElementDataType {
        match self {
            Self::Binary32(_values) => ElementDataType::Binary32,
            Self::BFloat16(_values) => ElementDataType::BFloat16,
        }
    }

    /// Returns the number of physical elements in the borrowed storage slice.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Binary32(values) => values.len(),
            Self::BFloat16(values) => values.len(),
        }
    }

    /// Returns whether the borrowed storage slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the first canonical index containing a nonfinite source value, if any.
    #[must_use]
    pub fn first_nonfinite(self, is_finite_bf16: impl Fn(BFloat16) -> bool) -> Option<usize> {
        match self {
            Self::Binary32(values) => values.iter().position(|value| !value.is_finite()),
            Self::BFloat16(values) => values.iter().position(|&value| !is_finite_bf16(value)),
        }
    }

    /// Returns whether the element at physical `index` is finite, or `None` if out of bounds.
    #[must_use]
    pub fn is_finite_at(
        self,
        index: usize,
        is_finite_bf16: impl Fn(BFloat16) -> bool,
    ) -> Option<bool> {
        match self {
            Self::Binary32(values) => values.get(index).map(|value| value.is_finite()),
            Self::BFloat16(values) => values.get(index).map(|&value| is_finite_bf16(value)),
        }
    }

    /// Returns the exact binary32 widening of the element at physical `index`, or `None` if out
    /// of bounds.
    #[must_use]
    pub fn binary32_at(self, index: usize, bf16_to_f32: impl Fn(BFloat16) -> f32) -> Option<f32> {
        match self {
            Self::Binary32(values) => values.get(index).copied(),
            Self::BFloat16(values) => values.get(index).copied().map(bf16_to_f32),
        }
    }
}

/// Fresh canonical host values from a completed dtype-conversion probe.
#[derive(Clone, Debug, PartialEq)]
pub enum DTypeConversionValues<BFloat16> {
    /// Fresh IEEE binary32 values.
    Binary32(Vec<f32>),
    /// Fresh bfloat16 values retaining exact storage bits.
    BFloat16(Vec<BFloat16>),
}

impl<BFloat16> DTypeConversionValues<BFloat16> {
    /// Returns the exact destination dtype represented by these values.
    #[must_use]
    pub const fn data_type(&self) -> ElementDataType {
        match self {
            Self::Binary32(_values) => ElementDataType::Binary32,
            Self::BFloat16(_values) => ElementDataType::BFloat16,
        }
    }
}

/// Fresh canonical row-major result from one dtype-conversion probe.
#[derive(Clone, Debug, PartialEq)]
pub struct DTypeConversionResult<BFloat16> {
    shape: TensorShape,
    values: DTypeConversionValues<BFloat16>,
}

impl<BFloat16> DTypeConversionResult<BFloat16> {
    /// Constructs a fresh conversion result from its owned shape and destination values.
    #[must_use]
    pub const fn new(shape: TensorShape, values: DTypeConversionValues<BFloat16>) -> Self {
        Self { shape, values }
    }

    /// Returns the independently owned result shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh destination values.
    #[must_use]
    pub const fn values(&self) -> &DTypeConversionValues<BFloat16> {
        &self.values
    }
}

/// Returns whether `destination` is one of the admitted host-probe destinations (`fp32` or `bf16`).
#[must_use]
pub const fn is_admitted_destination(destination: ElementDataType) -> bool {
    matches!(
        destination,
        ElementDataType::Binary32 | ElementDataType::BFloat16
    )
}

/// Returns whether `(source, destination)` is one of the three admitted conversion routes
/// (`fp32 -> fp32`, `fp32 -> bf16`, or `bf16 -> bf16`).
#[must_use]
pub const fn is_admitted_source_route(
    source: ElementDataType,
    destination: ElementDataType,
) -> bool {
    matches!(
        (source, destination),
        (ElementDataType::Binary32, ElementDataType::Binary32)
            | (ElementDataType::Binary32, ElementDataType::BFloat16)
            | (ElementDataType::BFloat16, ElementDataType::BFloat16)
    )
}

#[cfg(test)]
mod when_dtype_conversion_support_is_validated_tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct TestBf16(u16);

    impl TestBf16 {
        const fn is_finite(self) -> bool {
            (self.0 & 0x7F80) != 0x7F80
        }

        fn to_f32(self) -> f32 {
            f32::from_bits(u32::from(self.0) << 16)
        }
    }

    #[test]
    fn should_inspect_binary32_and_bfloat16_sources_and_results()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: binary32 and bfloat16 sources with finite and nonfinite entries.
        let f32_source = DTypeConversionSource::<TestBf16>::Binary32(&[1.0, f32::NAN]);
        let bf16_values = [TestBf16(0x3F80), TestBf16(0x7FC0)];
        let bf16_source = DTypeConversionSource::BFloat16(&bf16_values);
        let empty = DTypeConversionSource::<TestBf16>::Binary32(&[]);
        let shape = TensorShape::new(&[1])?;
        // When: sources are inspected and conversion results are constructed.
        let f32_result = DTypeConversionResult::<TestBf16>::new(
            shape.clone(),
            DTypeConversionValues::Binary32(vec![1.0]),
        );
        let bf16_result = DTypeConversionResult::new(
            shape.clone(),
            DTypeConversionValues::BFloat16(vec![TestBf16(0x3F80)]),
        );
        // Then: metadata, bounds, finiteness, widening, and result projections match.
        assert_eq!(f32_source.data_type(), ElementDataType::Binary32);
        assert_eq!(bf16_source.data_type(), ElementDataType::BFloat16);
        assert_eq!(f32_source.len(), 2);
        assert!(!f32_source.is_empty());
        assert!(empty.is_empty());
        assert_eq!(f32_source.first_nonfinite(TestBf16::is_finite), Some(1));
        assert_eq!(bf16_source.first_nonfinite(TestBf16::is_finite), Some(1));
        assert_eq!(f32_source.is_finite_at(0, TestBf16::is_finite), Some(true));
        assert_eq!(
            bf16_source.is_finite_at(1, TestBf16::is_finite),
            Some(false)
        );
        assert_eq!(bf16_source.is_finite_at(2, TestBf16::is_finite), None);
        assert_eq!(f32_source.binary32_at(0, TestBf16::to_f32), Some(1.0));
        assert_eq!(bf16_source.binary32_at(0, TestBf16::to_f32), Some(1.0));
        assert_eq!(bf16_source.binary32_at(2, TestBf16::to_f32), None);
        assert_eq!(f32_result.shape(), &shape);
        assert_eq!(f32_result.values().data_type(), ElementDataType::Binary32);
        assert_eq!(bf16_result.values().data_type(), ElementDataType::BFloat16);
        assert_eq!(
            f32_result.values(),
            &DTypeConversionValues::Binary32(vec![1.0])
        );
        assert_eq!(
            bf16_result.values(),
            &DTypeConversionValues::BFloat16(vec![TestBf16(0x3F80)])
        );
        Ok(())
    }

    #[test]
    fn should_admit_only_the_frozen_conversion_destinations_and_routes() {
        // Given: admitted and unadmitted destination and source-to-destination pairs.
        let destinations = [
            ElementDataType::Binary32,
            ElementDataType::BFloat16,
            ElementDataType::Binary16,
        ];
        // When: destination and source-route admission predicates are evaluated.
        let destination_ok = destinations.map(is_admitted_destination);
        let routes_ok = [
            is_admitted_source_route(ElementDataType::Binary32, ElementDataType::Binary32),
            is_admitted_source_route(ElementDataType::Binary32, ElementDataType::BFloat16),
            is_admitted_source_route(ElementDataType::BFloat16, ElementDataType::BFloat16),
            is_admitted_source_route(ElementDataType::BFloat16, ElementDataType::Binary32),
        ];
        // Then: only fp32 and bf16 destinations and the three frozen routes pass.
        assert_eq!(destination_ok, [true, true, false]);
        assert_eq!(routes_ok, [true, true, true, false]);
    }
}
