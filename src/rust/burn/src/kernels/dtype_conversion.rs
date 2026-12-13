//! Burn-owned host dtype-conversion probe.

#[cfg(test)]
#[path = "dtype_conversion/tests.rs"]
mod when_dtype_conversion_is_exercised_tests;

use burn::tensor::{DType, TensorData, bf16};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_device_support::dtype_conversion as shared_dtype_conversion;

use crate::host_boundary::{HostTensorShape, require_count};
use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};

/// One frozen source storage representation accepted by the Burn host probe.
pub type DTypeConversionSource<'storage> =
    shared_dtype_conversion::DTypeConversionSource<'storage, bf16>;

/// Exact contiguous host request for one frozen Burn dtype-conversion route.
///
/// This bounded request accepts only canonical zero-offset row-major storage. It is not a general
/// TensorView, materialization grant, resident tensor, or backend capability claim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DTypeConversionHostRequest<'storage> {
    shape: HostTensorShape<'storage>,
    source: DTypeConversionSource<'storage>,
    destination: ElementDataType,
}

impl<'storage> DTypeConversionHostRequest<'storage> {
    /// Validates the frozen route, exact contiguous extent, and all finite source values.
    ///
    /// Destination authority is checked before source authority or source traversal.
    ///
    /// # Errors
    ///
    /// Returns [`BurnGraphError`] before Burn owns storage when any boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        source: DTypeConversionSource<'storage>,
        destination: ElementDataType,
    ) -> Result<Self, BurnGraphError> {
        require_destination(destination)?;
        require_source(source.data_type(), destination)?;
        let shape = HostTensorShape::new(shape, BurnGraphTensorRole::DTypeConversionSource)?;
        require_count(
            BurnGraphTensorRole::DTypeConversionSource,
            shape.element_count(),
            source.len(),
        )?;
        validate_finite(source)?;
        Ok(Self {
            shape,
            source,
            destination,
        })
    }

    /// Returns the borrowed semantic shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated borrowed source storage.
    #[must_use]
    pub const fn source(&self) -> DTypeConversionSource<'storage> {
        self.source
    }

    /// Returns the admitted destination dtype.
    #[must_use]
    pub const fn destination(&self) -> ElementDataType {
        self.destination
    }
}

/// Validates every value in one borrowed contiguous rust_burn dtype source.
///
/// Finite normals, subnormals, and either signed zero are accepted for the exact binary32 and
/// bfloat16 representations consumed by this host-only Burn candidate. The source remains borrowed
/// and is never mutated or allocated into Burn storage.
///
/// # Errors
///
/// Returns [`BurnGraphError::NonFiniteHostInput`] with the first canonical element index when a
/// value is NaN or either infinity.
pub fn validate_finite(source: DTypeConversionSource<'_>) -> Result<(), BurnGraphError> {
    if let Some(index) = source.first_nonfinite(bf16::is_finite) {
        Err(BurnGraphError::NonFiniteHostInput {
            role: BurnGraphTensorRole::DTypeConversionSource,
            index,
        })
    } else {
        Ok(())
    }
}

/// Fresh canonical host values from a completed Burn dtype-conversion probe.
pub type DTypeConversionValues = shared_dtype_conversion::DTypeConversionValues<bf16>;

/// Fresh canonical row-major result from one Burn dtype-conversion probe.
pub type DTypeConversionResult = shared_dtype_conversion::DTypeConversionResult<bf16>;

/// Executes one frozen dtype route through Burn's owned [`TensorData`] conversion mechanism.
///
/// Admitted routes are fp32-to-fp32, fp32-to-bf16, and bf16-to-bf16. Ingress first copies the
/// borrowed source into Burn-owned storage, so even equal-dtype results are fresh. Burn then owns
/// the requested conversion and the result is copied into fresh canonical host storage before
/// publication. The source is never mutated.
///
/// This bounded host route does not claim that the eager Flex provider physically supports
/// bfloat16 tensors. It is nonresident, unregistered, arithmetic-unattested, limited to contiguous
/// zero-offset input, and not conformance-eligible; no device dtype or TensorView claim follows.
///
/// # Errors
///
/// Returns [`BurnGraphError`] when Burn data cannot be read as the requested destination or the
/// converted output is nonfinite.
pub fn execute_dtype_conversion_unattested(
    request: DTypeConversionHostRequest<'_>,
) -> Result<DTypeConversionResult, BurnGraphError> {
    let data = into_fresh_data(request.source, request.shape.dimensions())
        .convert_dtype(destination_dtype(request.destination)?);
    let expected = request.shape.element_count();
    let values = match request.destination {
        ElementDataType::Binary32 => {
            DTypeConversionValues::Binary32(read_values(&data, expected, |value: &f32| {
                value.is_finite()
            })?)
        }
        ElementDataType::BFloat16 => {
            DTypeConversionValues::BFloat16(read_values(&data, expected, |value: &bf16| {
                value.is_finite()
            })?)
        }
        destination => {
            return Err(BurnGraphError::UnsupportedDestinationDataType { destination });
        }
    };
    Ok(DTypeConversionResult::new(
        request.shape.shared().clone(),
        values,
    ))
}

fn into_fresh_data(source: DTypeConversionSource<'_>, dimensions: &[usize]) -> TensorData {
    match source {
        DTypeConversionSource::Binary32(values) => {
            TensorData::new(values.to_vec(), dimensions.to_vec())
        }
        DTypeConversionSource::BFloat16(values) => {
            TensorData::new(values.to_vec(), dimensions.to_vec())
        }
    }
}

fn read_values<Element, IsFinite>(
    data: &TensorData,
    expected: usize,
    is_finite: IsFinite,
) -> Result<Vec<Element>, BurnGraphError>
where
    Element: burn::tensor::Element,
    IsFinite: Fn(&Element) -> bool,
{
    let values = data
        .as_slice::<Element>()
        .map(<[Element]>::to_vec)
        .map_err(|error| BurnGraphError::TensorRead {
            stage: BurnGraphStage::DTypeConversionResult,
            detail: format!("{error:?}"),
        })?;
    require_materialized_count(expected, values.len())?;
    if let Some(index) = values.iter().position(|value| !is_finite(value)) {
        return Err(BurnGraphError::NonFiniteMaterialized {
            stage: BurnGraphStage::DTypeConversionResult,
            index,
        });
    }
    Ok(values)
}

fn require_materialized_count(expected: usize, actual: usize) -> Result<(), BurnGraphError> {
    if actual != expected {
        return Err(BurnGraphError::TensorElementCountMismatch {
            stage: BurnGraphStage::DTypeConversionResult,
            expected,
            actual,
        });
    }
    Ok(())
}

fn destination_dtype(destination: ElementDataType) -> Result<DType, BurnGraphError> {
    match destination {
        ElementDataType::Binary32 => Ok(DType::F32),
        ElementDataType::BFloat16 => Ok(DType::BF16),
        destination => Err(BurnGraphError::UnsupportedDestinationDataType { destination }),
    }
}

fn require_destination(destination: ElementDataType) -> Result<(), BurnGraphError> {
    destination_dtype(destination).map(|_dtype| ())
}

fn require_source(
    source: ElementDataType,
    destination: ElementDataType,
) -> Result<(), BurnGraphError> {
    if shared_dtype_conversion::is_admitted_source_route(source, destination) {
        Ok(())
    } else {
        Err(BurnGraphError::UnsupportedSourceDataType {
            source,
            destination,
        })
    }
}
