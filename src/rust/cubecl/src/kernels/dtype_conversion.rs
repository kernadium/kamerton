//! Manual arithmetic-unattested CubeCL dtype-conversion probe.

#[path = "dtype_conversion/execution.rs"]
mod execution;
#[path = "dtype_conversion/kernel.rs"]
mod kernel;
#[path = "dtype_conversion/view.rs"]
mod view;

#[cfg(test)]
#[path = "dtype_conversion/when_dtype_conversion_is_exercised_tests.rs"]
mod when_dtype_conversion_is_exercised_tests;

use half::bf16;
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_device_support::dtype_conversion as shared_dtype_conversion;

use self::view::DirectHostView;
use crate::{CubeClGraphError, CubeClGraphTensorRole};

pub use self::execution::execute_dtype_conversion_unattested;

/// One frozen source storage representation accepted by the CubeCL host probe.
pub type DTypeConversionSource<'storage> =
    shared_dtype_conversion::DTypeConversionSource<'storage, bf16>;

/// Validates every value in one borrowed contiguous rust_cubecl dtype source.
///
/// Finite normals, subnormals, and either signed zero are accepted for the exact binary32 and
/// bfloat16 representations consumed by this host-only CubeCL candidate. The source remains
/// borrowed and is never mutated or uploaded into CubeCL storage.
///
/// # Errors
///
/// Returns [`CubeClGraphError::NonFiniteHostInput`] with the first canonical element index when a
/// value is NaN or either infinity.
pub fn validate_finite(source: DTypeConversionSource<'_>) -> Result<(), CubeClGraphError> {
    if let Some(index) = source.first_nonfinite(bf16::is_finite) {
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::DTypeConversionSource,
            index,
        })
    } else {
        Ok(())
    }
}

/// Structural LAYOUT-001 class observed by the bounded stride/offset host projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DTypeConversionViewClass {
    /// Zero-offset canonical row-major storage, including rank zero.
    ContiguousZeroOffsetRowMajor,
    /// Zero-offset nonidentity stride-axis order.
    TransposedOrPermutedZeroOffset,
    /// Nonzero-offset canonical row-major storage.
    OffsetContiguous,
    /// Any other admitted conservative-nonoverlapping positive-stride projection.
    StridedNoncontiguous,
}

/// Exact host request for one frozen dtype-conversion route over a direct source view.
///
/// This operator-local DTO carries only the shape, strides, and offset required for direct
/// addressing. It is not the final facade-wide TensorView descriptor or a materialization grant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DTypeConversionHostRequest<'storage> {
    view: DirectHostView<'storage>,
    source: DTypeConversionSource<'storage>,
    destination: ElementDataType,
}

impl<'storage> DTypeConversionHostRequest<'storage> {
    /// Validates the frozen route, direct view, logical source extent, and finite logical values.
    ///
    /// Destination authority is checked before source-route authority, descriptor validation, or
    /// source traversal. Physical sentinel elements outside the admitted logical view are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when any boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        strides_elements: &[u64],
        storage_offset_elements: u64,
        source: DTypeConversionSource<'storage>,
        destination: ElementDataType,
    ) -> Result<Self, CubeClGraphError> {
        require_destination(destination)?;
        require_source(source.data_type(), destination)?;
        let view = DirectHostView::new(
            shape,
            strides_elements,
            storage_offset_elements,
            source.len(),
        )?;
        validate_logical_values(view, source)?;
        Ok(Self {
            view,
            source,
            destination,
        })
    }

    /// Returns the borrowed semantic shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.view.shape()
    }

    /// Returns the checked direct source strides in host elements.
    #[must_use]
    pub fn strides_elements(&self) -> &[usize] {
        self.view.strides()
    }

    /// Returns the checked logical-origin offset in host elements.
    #[must_use]
    pub const fn storage_offset_elements(&self) -> usize {
        self.view.storage_offset()
    }

    /// Returns the structural class of the direct source view.
    #[must_use]
    pub const fn view_class(&self) -> DTypeConversionViewClass {
        self.view.view_class()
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

/// Fresh canonical host values from a completed dtype-conversion probe.
pub type DTypeConversionValues = shared_dtype_conversion::DTypeConversionValues<bf16>;

/// Fresh canonical row-major result from one dtype-conversion probe.
pub type DTypeConversionResult = shared_dtype_conversion::DTypeConversionResult<bf16>;

fn require_destination(destination: ElementDataType) -> Result<(), CubeClGraphError> {
    if shared_dtype_conversion::is_admitted_destination(destination) {
        Ok(())
    } else {
        Err(CubeClGraphError::UnsupportedDestinationDataType { destination })
    }
}

fn require_source(
    source: ElementDataType,
    destination: ElementDataType,
) -> Result<(), CubeClGraphError> {
    if shared_dtype_conversion::is_admitted_source_route(source, destination) {
        Ok(())
    } else {
        Err(CubeClGraphError::UnsupportedSourceDataType {
            source,
            destination,
        })
    }
}

fn validate_logical_values(
    view: DirectHostView<'_>,
    source: DTypeConversionSource<'_>,
) -> Result<(), CubeClGraphError> {
    for logical_index in 0..view.element_count() {
        let storage_index = view.storage_index(logical_index)?;
        validate_source_value(source, storage_index, logical_index)?;
    }
    Ok(())
}

fn validate_source_value(
    source: DTypeConversionSource<'_>,
    storage_index: usize,
    canonical_index: usize,
) -> Result<(), CubeClGraphError> {
    match source.is_finite_at(storage_index, bf16::is_finite) {
        Some(true) => Ok(()),
        Some(false) => Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::DTypeConversionSource,
            index: canonical_index,
        }),
        None => Err(CubeClGraphError::ViewOutOfBounds {
            maximum_address: storage_index,
            storage_extent: source.len(),
        }),
    }
}
