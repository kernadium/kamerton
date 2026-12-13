//! Backend-free direct tensor conversion over admitted logical views.

use core::fmt;

use kamerton_contracts::v1::TensorShape;

use super::{
    BFloat16, DataTypeError, ElementDataType, Tensor, TensorElement, TensorView, TensorViewError,
};

/// One refusal before a complete backend-free tensor conversion becomes observable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorConversionError {
    /// A source or rounded destination value is nonfinite on the admitted route.
    NonFiniteValue {
        /// The representation in which finiteness was checked.
        data_type: ElementDataType,
    },
    /// Checked element-count conversion or result reservation exceeded the host extent.
    ExtentOverflow,
    /// An admitted source descriptor could not be traversed directly.
    UnsupportedView,
}

impl fmt::Display for TensorConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { data_type } => {
                write!(
                    formatter,
                    "{data_type} tensor-conversion value must be finite on every execution route"
                )
            }
            Self::ExtentOverflow => {
                formatter.write_str("tensor-conversion result extent overflowed")
            }
            Self::UnsupportedView => {
                formatter.write_str("tensor-conversion source view is unsupported")
            }
        }
    }
}

impl std::error::Error for TensorConversionError {}

impl From<DataTypeError> for TensorConversionError {
    fn from(error: DataTypeError) -> Self {
        match error {
            DataTypeError::NonFiniteValue { data_type } => Self::NonFiniteValue { data_type },
        }
    }
}

/// A sealed destination storage representation admitted by [`convert_tensor`].
///
/// The closed facade routes are binary64-to-binary32 and
/// binary64-to-bfloat16. Kernel compute-storage conversion remains a separate operation.
pub trait TensorConversionDestination:
    TensorElement + Copy + private::TensorConversionDestinationStorage
{
}

impl TensorConversionDestination for f32 {}
impl TensorConversionDestination for BFloat16 {}

/// Converts one borrowed binary64 tensor view into fresh canonical destination storage.
///
/// Logical elements are traversed directly in row-major coordinate order through any admitted
/// LAYOUT-001 view. Each value is rounded exactly once through the frozen direct-RNE scalar route.
/// The source is never mutated, no hidden materialization occurs, and the private destination is
/// returned only after every source and rounded result passes finite validation.
///
/// # Errors
///
/// Returns [`TensorConversionError`] without publishing a result when checked result extent,
/// source traversal, source finiteness, or rounded destination finiteness fails.
pub fn convert_tensor<Destination: TensorConversionDestination>(
    source: &TensorView<'_, f64>,
) -> Result<Tensor<Destination>, TensorConversionError> {
    convert_tensor_values(source, |source_value| {
        <Destination as private::TensorConversionDestinationStorage>::convert(source_value)
            .map_err(TensorConversionError::from)
    })
    .map_err(map_public_error)
}

/// One internal failure from the shared backend-free logical traversal.
pub(crate) enum TensorConversionTraversalError<ConversionError> {
    /// The caller-owned scalar conversion refused one logical element.
    Conversion(ConversionError),
    /// Checked element count or result reservation exceeded the host extent.
    ExtentOverflow,
    /// The admitted descriptor could not be traversed directly.
    UnsupportedView,
}

/// Applies one caller-owned scalar rule while owning the shared checked tensor-conversion loop.
pub(crate) fn convert_tensor_values<Source, Destination, ConversionError>(
    source: &TensorView<'_, Source>,
    mut convert: impl FnMut(Source) -> Result<Destination, ConversionError>,
) -> Result<Tensor<Destination>, TensorConversionTraversalError<ConversionError>>
where
    Source: TensorElement + Copy,
    Destination: TensorElement,
{
    let shape = source.shape();
    let element_count = usize::try_from(shape.element_count())
        .map_err(|_| TensorConversionTraversalError::ExtentOverflow)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(element_count)
        .map_err(|_| TensorConversionTraversalError::ExtentOverflow)?;

    let mut complete_indices = [0_u64; TensorShape::MAXIMUM_RANK];
    let logical_indices = complete_indices
        .get_mut(..shape.rank())
        .ok_or(TensorConversionTraversalError::UnsupportedView)?;
    for _ in 0..element_count {
        let source_value = *source.value_at(logical_indices).map_err(map_view_error)?;
        result.push(convert(source_value).map_err(TensorConversionTraversalError::Conversion)?);
        advance_logical_index(shape, logical_indices);
    }

    Tensor::new(result, shape.clone()).map_err(map_view_error)
}

fn map_public_error(
    error: TensorConversionTraversalError<TensorConversionError>,
) -> TensorConversionError {
    match error {
        TensorConversionTraversalError::Conversion(error) => error,
        TensorConversionTraversalError::ExtentOverflow => TensorConversionError::ExtentOverflow,
        TensorConversionTraversalError::UnsupportedView => TensorConversionError::UnsupportedView,
    }
}

fn map_view_error<ConversionError>(
    error: TensorViewError,
) -> TensorConversionTraversalError<ConversionError> {
    match error {
        TensorViewError::ExtentOverflow | TensorViewError::AllocationFailed => {
            TensorConversionTraversalError::ExtentOverflow
        }
        TensorViewError::RankMismatch
        | TensorViewError::ZeroStride
        | TensorViewError::ZeroTransformStep
        | TensorViewError::InvalidPermutation
        | TensorViewError::AxisOrderMismatch
        | TensorViewError::OutOfBounds
        | TensorViewError::OverlappingElements
        | TensorViewError::StorageLengthMismatch => TensorConversionTraversalError::UnsupportedView,
    }
}

fn advance_logical_index(shape: &TensorShape, logical_indices: &mut [u64]) {
    for (logical_index, dimension) in logical_indices.iter_mut().zip(shape.dimensions()).rev() {
        *logical_index += 1;
        if *logical_index < *dimension {
            return;
        }
        *logical_index = 0;
    }
}

mod private {
    use super::super::{
        BFloat16, DataTypeError, direct_round_binary64_to_bfloat16_bits,
        direct_round_binary64_to_binary32_bits, validate_bfloat16_finite,
        validate_binary32_finite_bits, validate_binary64_finite,
    };

    pub trait TensorConversionDestinationStorage {
        fn convert(value: f64) -> Result<Self, DataTypeError>
        where
            Self: Sized;
    }

    impl TensorConversionDestinationStorage for f32 {
        fn convert(value: f64) -> Result<Self, DataTypeError> {
            validate_binary64_finite(value)?;
            let result_bits = direct_round_binary64_to_binary32_bits(value);
            validate_binary32_finite_bits(result_bits)?;
            Ok(Self::from_bits(result_bits))
        }
    }

    impl TensorConversionDestinationStorage for BFloat16 {
        fn convert(value: f64) -> Result<Self, DataTypeError> {
            validate_binary64_finite(value)?;
            let result = Self::from_bits(direct_round_binary64_to_bfloat16_bits(value));
            validate_bfloat16_finite(result)?;
            Ok(result)
        }
    }
}
