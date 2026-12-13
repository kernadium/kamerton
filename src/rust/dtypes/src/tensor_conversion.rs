//! One backend-free direct-RNE host traversal; engines supply only their refusal mapping.

use crate::{
    BFloat16Bits, Binary32Bits, ScalarConversionDestination, ScalarConversionError,
    ScalarConversionRoute, convert_scalar,
};
use core::marker::PhantomData;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

/// Exact host-admission or scalar-conversion failure, without an engine role or backend stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorConversionError {
    /// A semantic dimension cannot fit the host.
    HostDimensionOutOfRange {
        /// Exact semantic dimension that cannot fit this host.
        dimension: u64,
    },
    /// The semantic element count cannot fit the host.
    HostElementCountOutOfRange {
        /// Exact complete semantic extent.
        element_count: u64,
    },
    /// Borrowed storage does not match the complete semantic extent.
    ElementCountMismatch {
        /// Extent required by the authenticated shape.
        expected: usize,
        /// Borrowed source extent actually supplied.
        actual: usize,
    },
    /// One scalar route refused a logical element.
    Scalar {
        /// Exact refusal from the existing scalar route.
        error: ScalarConversionError,
        /// First refused logical row-major index.
        index: usize,
    },
}

impl core::fmt::Display for TensorConversionError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "direct tensor conversion refused: {self:?}")
    }
}

impl std::error::Error for TensorConversionError {}

/// Engine-owned binding of backend-free refusal facts to its existing role/stage error types.
pub trait TensorConversionErrorMapping {
    /// Existing engine-specific public refusal type.
    type Error;
    /// Maps one refusal without admitting a route or changing its facts.
    fn map(error: TensorConversionError) -> Self::Error;
}

/// Borrowed zero-offset contiguous binary64 storage, authenticated before conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TensorConversionHostRequest<'storage, Mapping> {
    shape: &'storage TensorShape,
    source: &'storage [f64],
    route: ScalarConversionRoute,
    mapping: PhantomData<Mapping>,
}

impl<'storage, Mapping: TensorConversionErrorMapping>
    TensorConversionHostRequest<'storage, Mapping>
{
    /// Validates every host dimension, storage extent and source finite value in that order.
    ///
    /// # Errors
    /// Returns the caller's existing mapped host-admission refusal before any allocation.
    pub fn new(
        shape: &'storage TensorShape,
        source: &'storage [f64],
        route: ScalarConversionRoute,
    ) -> Result<Self, Mapping::Error> {
        for dimension in shape.dimensions() {
            usize::try_from(*dimension).map_err(|_| {
                Mapping::map(TensorConversionError::HostDimensionOutOfRange {
                    dimension: *dimension,
                })
            })?;
        }
        let expected = usize::try_from(shape.element_count()).map_err(|_| {
            Mapping::map(TensorConversionError::HostElementCountOutOfRange {
                element_count: shape.element_count(),
            })
        })?;
        if source.len() != expected {
            return Err(Mapping::map(TensorConversionError::ElementCountMismatch {
                expected,
                actual: source.len(),
            }));
        }
        if let Some(index) = source.iter().position(|value| !value.is_finite()) {
            return Err(Mapping::map(TensorConversionError::Scalar {
                error: ScalarConversionError::NonFiniteSource,
                index,
            }));
        }
        Ok(Self {
            shape,
            source,
            route,
            mapping: PhantomData,
        })
    }

    /// Returns the borrowed semantic shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape
    }
    /// Returns the exact borrowed binary64 storage.
    #[must_use]
    pub const fn source(&self) -> &'storage [f64] {
        self.source
    }
    /// Returns the exact selected direct-RNE route.
    #[must_use]
    pub const fn route(&self) -> ScalarConversionRoute {
        self.route
    }
}

/// Fresh canonical destination values; the caller supplies only its bfloat16 storage constructor.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorConversionValues<BFloat16> {
    /// Fresh IEEE binary32 values.
    Binary32(Vec<f32>),
    /// Fresh bfloat16 values retaining the exact directly rounded storage bits.
    BFloat16(Vec<BFloat16>),
}

impl<BFloat16> TensorConversionValues<BFloat16> {
    /// Returns the exact represented destination dtype.
    #[must_use]
    pub const fn data_type(&self) -> ElementDataType {
        match self {
            Self::Binary32(_) => ElementDataType::Binary32,
            Self::BFloat16(_) => ElementDataType::BFloat16,
        }
    }
}

/// Complete privately allocated canonical result of one direct tensor conversion.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorConversionResult<BFloat16> {
    shape: TensorShape,
    values: TensorConversionValues<BFloat16>,
    executed_route: ScalarConversionRoute,
}

impl<BFloat16> TensorConversionResult<BFloat16> {
    /// Returns the independently owned result shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }
    /// Returns the fresh destination values.
    #[must_use]
    pub const fn values(&self) -> &TensorConversionValues<BFloat16> {
        &self.values
    }
    /// Returns the exact executed route.
    #[must_use]
    pub const fn executed_route(&self) -> ScalarConversionRoute {
        self.executed_route
    }
    /// Direct canonical-host traversal requires no materialization.
    #[must_use]
    pub const fn materialization_count() -> usize {
        0
    }
}

/// Executes each logical element once through the existing exact scalar route.
///
/// No backend/device operation, numerical selection or capability claim occurs here. Failed
/// destination allocations remain private and drop on refusal. Source bytes are never mutated.
///
/// # Errors
/// Returns the caller's mapped scalar refusal at the first refused logical index.
pub fn convert_tensor<Mapping: TensorConversionErrorMapping, BFloat16>(
    request: TensorConversionHostRequest<'_, Mapping>,
    from_bfloat16_bits: impl Fn(u16) -> BFloat16,
) -> Result<TensorConversionResult<BFloat16>, Mapping::Error> {
    let values = match request.route {
        ScalarConversionRoute::Binary64ToBinary32DirectRneV1 => TensorConversionValues::Binary32(
            convert_values::<Mapping, _, _>(request.source, Binary32Bits, f32::from_bits)?,
        ),
        ScalarConversionRoute::Binary64ToBFloat16DirectRneV1 => TensorConversionValues::BFloat16(
            convert_values::<Mapping, _, _>(request.source, BFloat16Bits, from_bfloat16_bits)?,
        ),
    };
    Ok(TensorConversionResult {
        shape: request.shape.clone(),
        values,
        executed_route: request.route,
    })
}

fn convert_values<Mapping, Destination, Value>(
    source: &[f64],
    destination: Destination,
    from_bits: impl Fn(Destination::Bits) -> Value,
) -> Result<Vec<Value>, Mapping::Error>
where
    Mapping: TensorConversionErrorMapping,
    Destination: ScalarConversionDestination + Copy,
{
    source
        .iter()
        .copied()
        .enumerate()
        .map(|(index, value)| {
            convert_scalar(value, destination)
                .map(&from_bits)
                .map_err(|error| Mapping::map(TensorConversionError::Scalar { error, index }))
        })
        .collect()
}

#[cfg(test)]
mod when_direct_tensor_conversion_is_executed_tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct IdentityErrors;

    impl TensorConversionErrorMapping for IdentityErrors {
        type Error = TensorConversionError;
        fn map(error: TensorConversionError) -> Self::Error {
            error
        }
    }

    #[rstest::rstest]
    #[case::binary32(ScalarConversionRoute::Binary64ToBinary32DirectRneV1, [0x3f80_0000, 0xc000_0000])]
    #[case::bfloat16(ScalarConversionRoute::Binary64ToBFloat16DirectRneV1, [0x3f80, 0xc000])]
    fn should_borrow_and_preserve_source_when_exact_fresh_values_are_converted(
        #[case] route: ScalarConversionRoute,
        #[case] expected: [u32; 2],
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Given: one canonical shape, independent exact numeric answers and borrowed source.
        let shape = TensorShape::new(&[2])?;
        let source = [1.0, -2.0];
        let request = TensorConversionHostRequest::<IdentityErrors>::new(&shape, &source, route)?;
        assert!(core::ptr::eq(request.source(), source.as_slice()));
        // When: the single shared host traversal converts into fresh exact storage bits.
        let result = convert_tensor(request, core::convert::identity)?;
        // Then: exact answers, source immutability, owned shape and executed route are retained.
        let bits = match result.values() {
            TensorConversionValues::Binary32(values) => values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            TensorConversionValues::BFloat16(values) => {
                values.iter().map(|value| u32::from(*value)).collect()
            }
        };
        assert_eq!(bits, expected);
        assert_eq!(source, [1.0, -2.0]);
        assert_eq!(result.executed_route(), route);
        assert_eq!(result.shape(), &shape);
        assert!(!core::ptr::eq(result.shape(), &shape));
        Ok(())
    }

    #[test]
    fn should_refuse_extent_source_and_destination_when_first_invalid_index_is_bound()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: short storage, a late nonfinite source, and a finite destination overflow.
        let shape = TensorShape::new(&[2])?;
        let route = ScalarConversionRoute::Binary64ToBinary32DirectRneV1;
        let overflow = [1.0, f64::MAX];
        // When: source admission and destination conversion each reach their own refusal boundary.
        let short = TensorConversionHostRequest::<IdentityErrors>::new(&shape, &[1.0], route);
        let nonfinite =
            TensorConversionHostRequest::<IdentityErrors>::new(&shape, &[1.0, f64::NAN], route);
        let request = TensorConversionHostRequest::<IdentityErrors>::new(&shape, &overflow, route)?;
        let result = convert_tensor(request, core::convert::identity);
        // Then: extent/finite roles and the first failing index are exact; source is unchanged.
        let short_error = short
            .err()
            .ok_or("short source slice must refuse with ElementCountMismatch")?;
        assert_eq!(
            short_error,
            TensorConversionError::ElementCountMismatch {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            short_error.to_string(),
            "direct tensor conversion refused: ElementCountMismatch { expected: 2, actual: 1 }"
        );
        assert_eq!(
            nonfinite.map(|_| ()),
            Err(TensorConversionError::Scalar {
                error: ScalarConversionError::NonFiniteSource,
                index: 1
            })
        );
        assert_eq!(
            result.map(|_| ()),
            Err(TensorConversionError::Scalar {
                error: ScalarConversionError::NonFiniteResult,
                index: 1
            })
        );
        assert_eq!(overflow, [1.0, f64::MAX]);
        Ok(())
    }
}
