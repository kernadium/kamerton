//! Immutable owned contiguous tensors used for fresh kernel results.

use std::sync::Arc;

use kamerton_contracts::v1::TensorShape;

use super::{
    ElementDataType, NormalizedLayoutTransform, TensorElement, TensorView, TensorViewError,
};

/// One privately owned, canonical row-major tensor.
#[derive(Debug)]
pub struct Tensor<Element: TensorElement> {
    values: Box<[Element]>,
    shape: TensorShape,
    storage_identity: Arc<()>,
}

impl<Element: TensorElement + Clone> Clone for Tensor<Element> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            shape: self.shape.clone(),
            storage_identity: Arc::new(()),
        }
    }
}

impl<Element: TensorElement> Tensor<Element> {
    /// Adopts owned values only when their count exactly matches the checked shape.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError::StorageLengthMismatch`] when the extents differ.
    pub fn new(values: Vec<Element>, shape: TensorShape) -> Result<Self, TensorViewError> {
        let value_count =
            u64::try_from(values.len()).map_err(|_| TensorViewError::ExtentOverflow)?;
        if value_count != shape.element_count() {
            return Err(TensorViewError::StorageLengthMismatch);
        }
        Ok(Self {
            values: values.into_boxed_slice(),
            shape,
            storage_identity: Arc::new(()),
        })
    }

    /// Returns the immutable canonical row-major shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns an immutable view of the privately owned values.
    #[must_use]
    pub fn values(&self) -> &[Element] {
        &self.values
    }

    /// Returns the mandatory element-data-type descriptor identity implied by `Element`.
    #[must_use]
    pub const fn element_data_type(&self) -> ElementDataType {
        Element::ELEMENT_DATA_TYPE
    }

    /// Admits a stride-aware view over this tensor's complete owned allocation.
    ///
    /// The supplied storage offset is always relative to the allocation root. Callers cannot
    /// substitute a subslice as a new root, so every view of this tensor retains one stable
    /// storage identity.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] when rank, stride, address, or nonoverlap validation fails.
    pub fn admit_view(
        &self,
        shape: TensorShape,
        strides_elements: &[u64],
        storage_offset_elements: u64,
        axis_order: &[u8],
        transform: NormalizedLayoutTransform,
    ) -> Result<TensorView<'_, Element>, TensorViewError> {
        TensorView::admit(
            self,
            shape,
            strides_elements,
            storage_offset_elements,
            axis_order,
            transform,
        )
    }

    /// Borrows this tensor as a validated contiguous zero-offset view.
    ///
    /// # Errors
    ///
    /// Returns [`TensorViewError`] if the retained shape and storage no longer agree.
    pub fn view(&self) -> Result<TensorView<'_, Element>, TensorViewError> {
        TensorView::admit_contiguous(self, self.shape.clone())
    }

    pub(super) const fn storage_identity_token(&self) -> &Arc<()> {
        &self.storage_identity
    }
}
