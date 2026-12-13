//! Validated strided, offset matrix reads without an implicit materialization.

use super::KernelError;

/// A stored element widened only in a kernel register, never in a packed heap copy.
pub trait MatrixElement: Copy + Send + Sync {
    /// Reads the exact finite logical value as a binary32 kernel operand.
    fn binary32(self) -> f32;
    /// Retains the concrete storage type across the one partition-level backend call.
    fn operand(view: MatrixView<'_, Self>) -> super::MatrixOperand<'_>;
    /// Borrows existing binary32 storage where the element type needs no widening.
    fn binary32_storage(_values: &[Self]) -> Option<&[f32]> {
        None
    }
}

/// Named logical geometry and physical addressing, checked before a numerical loop.
#[derive(Clone, Copy, Debug)]
pub struct MatrixLayout {
    /// Logical row count.
    pub rows: usize,
    /// Logical column count.
    pub columns: usize,
    /// Physical element stride between rows.
    pub row_stride: usize,
    /// Physical element stride between columns.
    pub column_stride: usize,
    /// First physical element in the borrow.
    pub offset: usize,
}

impl MatrixElement for f32 {
    #[inline(always)]
    fn binary32_storage(values: &[Self]) -> Option<&[f32]> {
        Some(values)
    }
    #[inline(always)]
    fn binary32(self) -> f32 {
        self
    }
    fn operand(view: MatrixView<'_, Self>) -> super::MatrixOperand<'_> {
        super::MatrixOperand::Binary32(view)
    }
}

impl MatrixElement for kamerton_dtypes::BFloat16 {
    #[inline(always)]
    fn binary32(self) -> f32 {
        self.to_binary32()
    }
    fn operand(view: MatrixView<'_, Self>) -> super::MatrixOperand<'_> {
        super::MatrixOperand::BFloat16(view)
    }
}

/// Borrowed stored values and explicit addressing, without dtype/provider admission.
#[derive(Clone, Copy, Debug)]
pub struct MatrixView<'values, Element: MatrixElement = f32> {
    values: &'values [Element],
    rows: usize,
    columns: usize,
    row_stride: usize,
    column_stride: usize,
    offset: usize,
}

impl<'values, Element: MatrixElement> MatrixView<'values, Element> {
    /// Validates the complete extent once, before a numerical loop is entered.
    ///
    /// # Errors
    /// Refuses empty shapes, overflowing addresses or storage outside the borrow.
    pub fn new(values: &'values [Element], layout: MatrixLayout) -> Result<Self, KernelError> {
        let view = Self::from_admitted(values, layout)?;
        view.require_finite()?;
        Ok(view)
    }

    // LogicalTensor already authenticated and checked the producing store. Do not scan it
    // again for every graph contraction; geometry is still independently checked here.
    pub(crate) fn from_admitted(
        values: &'values [Element],
        layout: MatrixLayout,
    ) -> Result<Self, KernelError> {
        let MatrixLayout {
            rows,
            columns,
            row_stride,
            column_stride,
            offset,
        } = layout;
        if rows == 0 || columns == 0 {
            return Err(KernelError::InvalidShape);
        }
        let last_row = (rows - 1)
            .checked_mul(row_stride)
            .ok_or(KernelError::AddressOverflow)?;
        let last_column = (columns - 1)
            .checked_mul(column_stride)
            .ok_or(KernelError::AddressOverflow)?;
        let end = offset
            .checked_add(last_row)
            .and_then(|value| value.checked_add(last_column))
            .and_then(|value| value.checked_add(1))
            .ok_or(KernelError::AddressOverflow)?;
        if end > values.len() {
            return Err(KernelError::StorageExtent);
        }
        Ok(Self {
            values,
            rows,
            columns,
            row_stride,
            column_stride,
            offset,
        })
    }

    /// Returns logical rows, independent of the physical orientation.
    #[must_use]
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Returns logical columns, independent of the physical orientation.
    #[must_use]
    pub const fn columns(self) -> usize {
        self.columns
    }

    /// Borrows an in-domain contiguous binary32 row strip without materialization.
    /// Strided or BF16 storage returns `None`, retaining its exact logical addressing.
    #[must_use]
    #[inline(always)]
    pub fn binary32_strip(self, row: usize, column: usize, count: usize) -> Option<&'values [f32]> {
        Element::binary32_storage(self.contiguous_strip(row, column, count)?)
    }

    #[inline(always)]
    pub(super) fn contiguous_strip(
        self,
        row: usize,
        column: usize,
        count: usize,
    ) -> Option<&'values [Element]> {
        if self.column_stride != 1
            || row >= self.rows
            || column > self.columns
            || count > self.columns - column
        {
            return None;
        }
        let start = self.offset + row * self.row_stride + column;
        Some(&self.values[start..start + count])
    }

    pub(super) const fn contiguous_contraction(self) -> bool {
        self.row_stride == 1 && self.column_stride != 1
    }

    /// Transposes only the addressing record, without allocating or copying data.
    #[must_use]
    pub const fn transpose(self) -> Self {
        Self {
            rows: self.columns,
            columns: self.rows,
            row_stride: self.column_stride,
            column_stride: self.row_stride,
            ..self
        }
    }

    /// Returns a checked logical column subview without copying elements.
    ///
    /// # Errors
    /// Refuses empty, out-of-bounds, or overflowing column ranges.
    pub fn slice_columns(
        self,
        first_column: usize,
        column_count: usize,
    ) -> Result<Self, KernelError> {
        if column_count == 0
            || first_column > self.columns
            || column_count > self.columns - first_column
        {
            return Err(KernelError::InvalidShape);
        }
        let delta = first_column
            .checked_mul(self.column_stride)
            .ok_or(KernelError::AddressOverflow)?;
        let offset = self
            .offset
            .checked_add(delta)
            .ok_or(KernelError::AddressOverflow)?;
        Self::from_admitted(
            self.values,
            MatrixLayout {
                rows: self.rows,
                columns: column_count,
                row_stride: self.row_stride,
                column_stride: self.column_stride,
                offset,
            },
        )
    }

    #[inline(always)]
    pub(crate) fn contiguous_row(
        self,
        row: usize,
        column: usize,
        count: usize,
    ) -> Option<&'values [Element]> {
        self.contiguous_strip(row, column, count)
    }

    #[inline(always)]
    pub(crate) const fn is_col_major(self) -> bool {
        self.contiguous_contraction()
    }

    #[inline(always)]
    pub(crate) fn load_raw(self, row: usize, column: usize) -> Element {
        self.values[self.offset + row * self.row_stride + column * self.column_stride]
    }

    #[inline(always)]
    pub(crate) fn load(self, row: usize, column: usize) -> f32 {
        self.load_raw(row, column).binary32()
    }

    pub(super) fn require_finite(self) -> Result<(), KernelError> {
        // A zero stride repeats an already-checked physical element, not new input bytes.
        let rows = if self.row_stride == 0 { 1 } else { self.rows };
        let columns = if self.column_stride == 0 {
            1
        } else {
            self.columns
        };
        for row in 0..rows {
            for column in 0..columns {
                if !self.load(row, column).is_finite() {
                    return Err(KernelError::NonFinite);
                }
            }
        }
        Ok(())
    }
}
