//! Borrowed stride-aware tensor views for educational numerical kernels.

use core::fmt;

use kamerton_contracts::v1::TensorShape;

use super::layout_transform::validate_permutation;
use super::storage_identity::RetainedStorageIdentity;
use super::{ElementDataType, NormalizedLayoutTransform, StorageIdentity, Tensor, TensorElement};

/// The four closed LAYOUT-001 view classes represented by the Rust educational slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorViewClass {
    /// Canonical row-major strides over an allocation beginning at element zero.
    ContiguousZeroOffsetRowMajor,
    /// A zero-offset view with nonidentity axis-order or transform provenance.
    TransposedOrPermutedZeroOffset,
    /// Canonical row-major strides beginning at a nonzero storage offset.
    OffsetContiguous,
    /// Any other admitted conservative-nonoverlapping stride pattern.
    StridedNoncontiguous,
}

/// One refusal while admitting or indexing a borrowed tensor view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorViewError {
    /// The number of strides or indices differs from the tensor rank.
    RankMismatch,
    /// A stride is zero.
    ZeroStride,
    /// A normalized transform step is zero.
    ZeroTransformStep,
    /// An axis vector is not an exact permutation.
    InvalidPermutation,
    /// Declared axis order disagrees with deterministic slowest-to-fastest stride order.
    AxisOrderMismatch,
    /// Checked storage-address arithmetic overflowed.
    ExtentOverflow,
    /// A logical coordinate or the resulting storage address is outside its bound.
    OutOfBounds,
    /// The stride pattern does not prove that distinct logical elements cannot overlap.
    OverlappingElements,
    /// Owned contiguous storage has a different element count from its shape.
    StorageLengthMismatch,
    /// Small descriptor storage could not be reserved.
    AllocationFailed,
}

impl fmt::Display for TensorViewError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankMismatch
            | Self::ZeroStride
            | Self::ZeroTransformStep
            | Self::InvalidPermutation
            | Self::AxisOrderMismatch => format_descriptor_error(*self, formatter),
            Self::ExtentOverflow
            | Self::OutOfBounds
            | Self::OverlappingElements
            | Self::StorageLengthMismatch
            | Self::AllocationFailed => format_storage_error(*self, formatter),
        }
    }
}

impl std::error::Error for TensorViewError {}

/// One immutable, non-owning logical tensor view over typed storage.
#[derive(Clone, Debug)]
pub struct TensorView<'storage, Element: TensorElement> {
    storage_owner: &'storage Tensor<Element>,
    shape: TensorShape,
    strides_elements: Box<[u64]>,
    storage_offset_elements: u64,
    storage_extent_elements: u64,
    axis_order: Box<[u8]>,
    transform: NormalizedLayoutTransform,
    view_class: TensorViewClass,
}

impl<'storage, Element: TensorElement> TensorView<'storage, Element> {
    /// Admits a stride-aware view after checked bounds and conservative nonoverlap validation.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when rank, stride, address, or nonoverlap validation fails.
    pub(super) fn admit(
        storage_owner: &'storage Tensor<Element>,
        shape: TensorShape,
        strides_elements: &[u64],
        storage_offset_elements: u64,
        axis_order: &[u8],
        transform: NormalizedLayoutTransform,
    ) -> Result<Self, TensorViewError> {
        if strides_elements.len() != shape.rank()
            || axis_order.len() != shape.rank()
            || transform.source_axis_for_logical_axis().len() != shape.rank()
            || transform.step_elements().len() != shape.rank()
        {
            return Err(TensorViewError::RankMismatch);
        }
        if strides_elements.contains(&0) {
            return Err(TensorViewError::ZeroStride);
        }
        let storage_extent = u64::try_from(storage_owner.values().len())
            .map_err(|_| TensorViewError::ExtentOverflow)?;
        validate_bounds(
            &shape,
            strides_elements,
            storage_offset_elements,
            storage_extent,
        )?;
        validate_nonoverlap(
            &shape,
            strides_elements,
            storage_offset_elements,
            storage_extent,
        )?;
        validate_axis_order(strides_elements, axis_order)?;
        let canonical_strides = canonical_row_major_strides(&shape)?;
        let view_class = classify(
            strides_elements,
            &canonical_strides,
            storage_offset_elements,
            axis_order,
            &transform,
        );
        Ok(Self {
            storage_owner,
            shape,
            strides_elements: strides_elements.into(),
            storage_offset_elements,
            storage_extent_elements: storage_extent,
            axis_order: axis_order.into(),
            transform,
            view_class,
        })
    }

    /// Admits a canonical zero-offset row-major view.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when shape arithmetic or storage bounds do not agree.
    pub(super) fn admit_contiguous(
        storage_owner: &'storage Tensor<Element>,
        shape: TensorShape,
    ) -> Result<Self, TensorViewError> {
        let strides = canonical_row_major_strides(&shape)?;
        let axis_order = identity_axis_order(shape.rank())?;
        let transform = NormalizedLayoutTransform::identity(shape.rank())?;
        Self::admit(storage_owner, shape, &strides, 0, &axis_order, transform)
    }

    /// Returns the immutable logical shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns element strides in logical-axis order.
    #[must_use]
    pub fn strides_elements(&self) -> &[u64] {
        &self.strides_elements
    }

    /// Returns the logical origin's offset into the borrowed storage.
    #[must_use]
    pub const fn storage_offset_elements(&self) -> u64 {
        self.storage_offset_elements
    }

    /// Returns the exact admitted storage-region extent in logical elements.
    #[must_use]
    pub const fn storage_extent_elements(&self) -> u64 {
        self.storage_extent_elements
    }

    /// Returns the mandatory element-data-type descriptor identity implied by `Element`.
    #[must_use]
    pub const fn element_data_type(&self) -> ElementDataType {
        Element::ELEMENT_DATA_TYPE
    }

    /// Returns an opaque token for exact admitted-storage identity comparisons.
    #[must_use]
    pub const fn storage_identity(&self) -> StorageIdentity<'storage, Element> {
        StorageIdentity::new(self.storage_owner)
    }

    /// Retains this allocation root's opaque identity for an engine-owned lifecycle record.
    pub(crate) fn retained_storage_identity(&self) -> RetainedStorageIdentity {
        RetainedStorageIdentity::new(self.storage_owner.storage_identity_token())
    }

    /// Returns axes in deterministic slowest-changing to fastest-changing order.
    #[must_use]
    pub fn axis_order(&self) -> &[u8] {
        &self.axis_order
    }

    /// Returns normalized source-axis and positive-step transform provenance.
    #[must_use]
    pub const fn transform(&self) -> &NormalizedLayoutTransform {
        &self.transform
    }

    /// Returns the single ordered LAYOUT-001 view classification.
    #[must_use]
    pub const fn view_class(&self) -> TensorViewClass {
        self.view_class
    }

    /// Borrows one element at an exact logical coordinate.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when the coordinate rank or any coordinate is invalid.
    pub fn value_at(&self, logical_indices: &[u64]) -> Result<&Element, TensorViewError> {
        if logical_indices.len() != self.shape.rank() {
            return Err(TensorViewError::RankMismatch);
        }
        let mut storage_index = self.storage_offset_elements;
        for ((index, dimension), stride) in logical_indices
            .iter()
            .zip(self.shape.dimensions())
            .zip(self.strides_elements())
        {
            if index >= dimension {
                return Err(TensorViewError::OutOfBounds);
            }
            storage_index = checked_add(storage_index, checked_multiply(*index, *stride)?)?;
        }
        let native_index =
            usize::try_from(storage_index).map_err(|_| TensorViewError::ExtentOverflow)?;
        self.storage_owner
            .values()
            .get(native_index)
            .ok_or(TensorViewError::OutOfBounds)
    }

    /// Borrows one line of a rank-two view, in logical order, as one storage slice: the elements
    /// along `axis` at coordinate `fixed` on the other axis. Only a stride of one along `axis`
    /// stores them next to each other; any other stride returns `None`, and the caller keeps
    /// addressing each element through [`Self::value_at`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when the view is not rank two, `axis` is neither 0 nor 1,
    /// `fixed` is out of bounds, or the line lies outside the borrowed storage.
    pub(crate) fn contiguous_line(
        &self,
        axis: usize,
        fixed: u64,
    ) -> Result<Option<&'storage [Element]>, TensorViewError> {
        let ([rows, columns], [row_stride, column_stride]) =
            (self.shape.dimensions(), self.strides_elements())
        else {
            return Err(TensorViewError::RankMismatch);
        };
        let (length, line_stride, fixed_extent, fixed_stride) = match axis {
            0 => (*rows, *row_stride, *columns, *column_stride),
            1 => (*columns, *column_stride, *rows, *row_stride),
            _ => return Err(TensorViewError::RankMismatch),
        };
        if line_stride != 1 {
            return Ok(None);
        }
        if fixed >= fixed_extent {
            return Err(TensorViewError::OutOfBounds);
        }
        let start = checked_add(
            self.storage_offset_elements,
            checked_multiply(fixed, fixed_stride)?,
        )?;
        let end = checked_add(start, length)?;
        let native =
            |index: u64| usize::try_from(index).map_err(|_| TensorViewError::ExtentOverflow);
        self.storage_owner
            .values()
            .get(native(start)?..native(end)?)
            .map(Some)
            .ok_or(TensorViewError::OutOfBounds)
    }

    /// Creates a rank-two logical transpose that retains the same admitted storage identity.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError::RankMismatch`] unless this view has exactly two axes, or a
    /// checked descriptor error if its existing admitted metadata cannot be transposed.
    pub(crate) fn transpose_rank_two(&self) -> Result<Self, TensorViewError> {
        let [first_dimension, second_dimension] = self.shape.dimensions() else {
            return Err(TensorViewError::RankMismatch);
        };
        let [first_stride, second_stride] = self.strides_elements() else {
            return Err(TensorViewError::RankMismatch);
        };
        let [first_source_axis, second_source_axis] = self.transform.source_axis_for_logical_axis()
        else {
            return Err(TensorViewError::RankMismatch);
        };
        let [first_step, second_step] = self.transform.step_elements() else {
            return Err(TensorViewError::RankMismatch);
        };
        let transposed_shape = TensorShape::new(&[*second_dimension, *first_dimension])
            .map_err(|_| TensorViewError::ExtentOverflow)?;
        let transposed_strides = [*second_stride, *first_stride];
        let transposed_axis_order = if transposed_strides[0] >= transposed_strides[1] {
            [0, 1]
        } else {
            [1, 0]
        };
        let transposed_transform = NormalizedLayoutTransform::new(
            &[*second_source_axis, *first_source_axis],
            &[*second_step, *first_step],
        )?;
        Self::admit(
            self.storage_owner,
            transposed_shape,
            &transposed_strides,
            self.storage_offset_elements,
            &transposed_axis_order,
            transposed_transform,
        )
    }
}

fn canonical_row_major_strides(shape: &TensorShape) -> Result<Vec<u64>, TensorViewError> {
    let mut strides = vec![0; shape.rank()];
    let mut next_stride = 1_u64;
    for axis in (0..shape.rank()).rev() {
        let Some(stride) = strides.get_mut(axis) else {
            return Err(TensorViewError::RankMismatch);
        };
        *stride = next_stride;
        let Some(dimension) = shape.dimensions().get(axis) else {
            return Err(TensorViewError::RankMismatch);
        };
        next_stride = checked_multiply(next_stride, *dimension)?;
    }
    Ok(strides)
}

fn identity_axis_order(rank: usize) -> Result<Vec<u8>, TensorViewError> {
    let mut axes = Vec::new();
    axes.try_reserve_exact(rank)
        .map_err(|_| TensorViewError::AllocationFailed)?;
    for axis in 0..rank {
        axes.push(u8::try_from(axis).map_err(|_| TensorViewError::ExtentOverflow)?);
    }
    Ok(axes)
}

fn validate_axis_order(strides: &[u64], axis_order: &[u8]) -> Result<(), TensorViewError> {
    validate_permutation(axis_order)?;
    let mut expected = identity_axis_order(strides.len())?;
    expected.sort_by(|left, right| {
        strides[usize::from(*right)]
            .cmp(&strides[usize::from(*left)])
            .then_with(|| left.cmp(right))
    });
    if axis_order != expected {
        return Err(TensorViewError::AxisOrderMismatch);
    }
    Ok(())
}

fn validate_bounds(
    shape: &TensorShape,
    strides: &[u64],
    offset: u64,
    storage_extent: u64,
) -> Result<(), TensorViewError> {
    let mut maximum_address = offset;
    for (dimension, stride) in shape.dimensions().iter().zip(strides) {
        maximum_address = checked_add(maximum_address, checked_multiply(dimension - 1, *stride)?)?;
    }
    if maximum_address >= storage_extent {
        return Err(TensorViewError::OutOfBounds);
    }
    Ok(())
}

fn validate_nonoverlap(
    shape: &TensorShape,
    strides: &[u64],
    offset: u64,
    storage_extent: u64,
) -> Result<(), TensorViewError> {
    let mut varying_axes: Vec<usize> = shape
        .dimensions()
        .iter()
        .enumerate()
        .filter_map(|(axis, dimension)| (*dimension > 1).then_some(axis))
        .collect();
    varying_axes.sort_by_key(|axis| strides.get(*axis).copied());
    let mut covered_span = 1_u64;
    for axis in varying_axes {
        let Some(stride) = strides.get(axis).copied() else {
            return Err(TensorViewError::RankMismatch);
        };
        if stride < covered_span {
            return Err(TensorViewError::OverlappingElements);
        }
        let Some(dimension) = shape.dimensions().get(axis).copied() else {
            return Err(TensorViewError::RankMismatch);
        };
        covered_span = checked_add(covered_span, checked_multiply(dimension - 1, stride)?)?;
    }
    if checked_add(offset, covered_span)? > storage_extent {
        return Err(TensorViewError::OutOfBounds);
    }
    Ok(())
}

fn classify(
    strides: &[u64],
    canonical_strides: &[u64],
    offset: u64,
    axis_order: &[u8],
    transform: &NormalizedLayoutTransform,
) -> TensorViewClass {
    let identity_axis_order = axis_order
        .iter()
        .enumerate()
        .all(|(axis, declared_axis)| usize::from(*declared_axis) == axis);
    let zero_offset = offset == 0;
    let canonical_layout =
        has_canonical_layout(strides, canonical_strides, identity_axis_order, transform);
    let permuted_layout = !identity_axis_order || transform.has_nonidentity_permutation();
    let offset_contiguous_layout = strides == canonical_strides && transform.is_identity();
    if zero_offset && canonical_layout {
        TensorViewClass::ContiguousZeroOffsetRowMajor
    } else if zero_offset && permuted_layout {
        TensorViewClass::TransposedOrPermutedZeroOffset
    } else if !zero_offset && offset_contiguous_layout {
        TensorViewClass::OffsetContiguous
    } else {
        TensorViewClass::StridedNoncontiguous
    }
}

fn has_canonical_layout(
    strides: &[u64],
    canonical_strides: &[u64],
    identity_axis_order: bool,
    transform: &NormalizedLayoutTransform,
) -> bool {
    strides == canonical_strides && identity_axis_order && transform.is_identity()
}

fn format_descriptor_error(
    error: TensorViewError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        TensorViewError::RankMismatch => "tensor view rank does not match its shape",
        TensorViewError::ZeroStride => "tensor view strides must be positive",
        TensorViewError::ZeroTransformStep => "tensor transform steps must be positive",
        TensorViewError::InvalidPermutation => "tensor axes must be an exact permutation",
        TensorViewError::AxisOrderMismatch => "tensor axis order does not match its strides",
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn format_storage_error(error: TensorViewError, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    let message = match error {
        TensorViewError::ExtentOverflow => "tensor view extent arithmetic overflowed",
        TensorViewError::OutOfBounds => "tensor view address is outside storage",
        TensorViewError::OverlappingElements => {
            "tensor view does not prove nonoverlapping elements"
        }
        TensorViewError::StorageLengthMismatch => "tensor storage length does not match its shape",
        TensorViewError::AllocationFailed => "tensor descriptor storage could not be reserved",
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn checked_multiply(left: u64, right: u64) -> Result<u64, TensorViewError> {
    left.checked_mul(right)
        .ok_or(TensorViewError::ExtentOverflow)
}

fn checked_add(left: u64, right: u64) -> Result<u64, TensorViewError> {
    left.checked_add(right)
        .ok_or(TensorViewError::ExtentOverflow)
}
