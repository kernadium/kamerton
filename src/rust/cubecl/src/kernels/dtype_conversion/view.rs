//! Operator-local checked stride/offset projection for dtype conversion.

use kamerton_contracts::v1::TensorShape;

use super::DTypeConversionViewClass;
use crate::host_boundary::{HostTensorShape, host_dimension};
use crate::{CubeClGraphError, CubeClGraphTensorRole};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DirectHostView<'shape> {
    shape: HostTensorShape<'shape>,
    strides: [usize; TensorShape::MAXIMUM_RANK],
    canonical_strides: [usize; TensorShape::MAXIMUM_RANK],
    storage_offset: usize,
    view_class: DTypeConversionViewClass,
}

impl<'shape> DirectHostView<'shape> {
    pub(super) fn new(
        shape: &'shape TensorShape,
        strides: &[u64],
        storage_offset: u64,
        storage_extent: usize,
    ) -> Result<Self, CubeClGraphError> {
        let role = CubeClGraphTensorRole::DTypeConversionSource;
        let shape = HostTensorShape::new(shape, role)?;
        if strides.len() != shape.dimensions().len() {
            return Err(CubeClGraphError::InvalidRank {
                role,
                expected: shape.dimensions().len(),
                actual: strides.len(),
            });
        }
        let strides = checked_strides(strides, role)?;
        let storage_offset = host_dimension(role, storage_offset)?;
        let canonical_strides = canonical_strides(shape)?;
        validate_bounds(shape, &strides, storage_offset, storage_extent)?;
        validate_nonoverlap(shape, &strides)?;
        let view_class = classify(shape, &strides, &canonical_strides, storage_offset);
        Ok(Self {
            shape,
            strides,
            canonical_strides,
            storage_offset,
            view_class,
        })
    }

    pub(super) const fn shape(self) -> &'shape TensorShape {
        self.shape.shared()
    }

    pub(super) fn dimensions(&self) -> &[usize] {
        self.shape.dimensions()
    }

    pub(super) fn strides(&self) -> &[usize] {
        &self.strides[..self.shape.dimensions().len()]
    }

    pub(super) const fn storage_offset(self) -> usize {
        self.storage_offset
    }

    pub(super) const fn element_count(self) -> usize {
        self.shape.element_count()
    }

    pub(super) const fn view_class(self) -> DTypeConversionViewClass {
        self.view_class
    }

    pub(super) fn storage_index(self, logical_index: usize) -> Result<usize, CubeClGraphError> {
        let mut remainder = logical_index;
        let mut storage_index = self.storage_offset;
        for axis in 0..self.shape.dimensions().len() {
            let coordinate = remainder / self.canonical_strides[axis];
            remainder %= self.canonical_strides[axis];
            storage_index = checked_add(
                storage_index,
                checked_multiply(coordinate, self.strides[axis])?,
            )?;
        }
        Ok(storage_index)
    }
}

fn checked_strides(
    source: &[u64],
    role: CubeClGraphTensorRole,
) -> Result<[usize; TensorShape::MAXIMUM_RANK], CubeClGraphError> {
    let mut strides = [0; TensorShape::MAXIMUM_RANK];
    for (axis, stride) in source.iter().copied().enumerate() {
        if stride == 0 {
            return Err(CubeClGraphError::ZeroViewStride { axis });
        }
        strides[axis] = host_dimension(role, stride)?;
    }
    Ok(strides)
}

fn canonical_strides(
    shape: HostTensorShape<'_>,
) -> Result<[usize; TensorShape::MAXIMUM_RANK], CubeClGraphError> {
    let mut strides = [0; TensorShape::MAXIMUM_RANK];
    let mut next_stride = 1_usize;
    for axis in (0..shape.dimensions().len()).rev() {
        strides[axis] = next_stride;
        next_stride = checked_multiply(next_stride, shape.dimensions()[axis])?;
    }
    Ok(strides)
}

fn validate_bounds(
    shape: HostTensorShape<'_>,
    strides: &[usize; TensorShape::MAXIMUM_RANK],
    storage_offset: usize,
    storage_extent: usize,
) -> Result<(), CubeClGraphError> {
    let mut maximum_address = storage_offset;
    for (axis, dimension) in shape.dimensions().iter().copied().enumerate() {
        let axis_span = checked_multiply(dimension - 1, strides[axis])?;
        maximum_address = checked_add(maximum_address, axis_span)?;
    }
    if maximum_address >= storage_extent {
        return Err(CubeClGraphError::ViewOutOfBounds {
            maximum_address,
            storage_extent,
        });
    }
    Ok(())
}

fn validate_nonoverlap(
    shape: HostTensorShape<'_>,
    strides: &[usize; TensorShape::MAXIMUM_RANK],
) -> Result<(), CubeClGraphError> {
    let mut varying_axes = [0_usize; TensorShape::MAXIMUM_RANK];
    let mut varying_count = 0;
    for (axis, dimension) in shape.dimensions().iter().copied().enumerate() {
        if dimension > 1 {
            varying_axes[varying_count] = axis;
            varying_count += 1;
        }
    }
    varying_axes[..varying_count].sort_by_key(|axis| strides[*axis]);
    let mut covered_span = 1_usize;
    for axis in varying_axes[..varying_count].iter().copied() {
        if strides[axis] < covered_span {
            return Err(CubeClGraphError::OverlappingViewElements);
        }
        let axis_span = checked_multiply(shape.dimensions()[axis] - 1, strides[axis])?;
        covered_span = checked_add(covered_span, axis_span)?;
    }
    Ok(())
}

fn classify(
    shape: HostTensorShape<'_>,
    strides: &[usize; TensorShape::MAXIMUM_RANK],
    canonical: &[usize; TensorShape::MAXIMUM_RANK],
    storage_offset: usize,
) -> DTypeConversionViewClass {
    let rank = shape.dimensions().len();
    let canonical = strides[..rank] == canonical[..rank];
    let identity_axis_order =
        (0..rank).all(|left| ((left + 1)..rank).all(|right| strides[left] >= strides[right]));
    match (storage_offset == 0, canonical, identity_axis_order) {
        (true, true, true) => DTypeConversionViewClass::ContiguousZeroOffsetRowMajor,
        (true, _canonical, false) => DTypeConversionViewClass::TransposedOrPermutedZeroOffset,
        (false, true, true) => DTypeConversionViewClass::OffsetContiguous,
        _other => DTypeConversionViewClass::StridedNoncontiguous,
    }
}

fn checked_multiply(left: usize, right: usize) -> Result<usize, CubeClGraphError> {
    left.checked_mul(right)
        .ok_or(CubeClGraphError::ViewExtentOverflow)
}

fn checked_add(left: usize, right: usize) -> Result<usize, CubeClGraphError> {
    left.checked_add(right)
        .ok_or(CubeClGraphError::ViewExtentOverflow)
}
