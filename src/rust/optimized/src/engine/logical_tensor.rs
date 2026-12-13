//! Actual two-byte BF16 or four-byte FP32 stores, widened only for scalar arithmetic.

use super::EngineError;
use crate::kernels::{
    MatrixElement, MatrixProductExecution, MatrixView, PackedBFloat16Panel, SCALAR_OUTPUT_LANES,
    matrix_product, matrix_product_packed,
};
use kamerton_dtypes::{BFloat16, direct_round_binary64_to_bfloat16_bits, validate_bfloat16_finite};

mod destination;
mod input_store;
pub(super) use destination::allocate_values;
pub(super) use input_store::{ELEMENTWISE_MINIMUM_WORK_PER_WORKER, elementwise_row_plan};

#[cfg(test)]
thread_local! {
    static BIAS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_bias_reads() -> usize {
    BIAS_READS.with(|count| count.replace(0))
}

/// The implemented native compute/storage modes, both with binary32 accumulators.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputeProfile {
    /// Conformance storage with one BF16 rounding at each logical store.
    BFloat16,
    /// Diagnostic binary32 compute and storage.
    Binary32,
}

/// Actual projection association, retained with forward/cache evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionContractionRoute {
    /// One ascending-K accumulator per output lane, including all tails.
    AscendingK,
}

impl ProjectionContractionRoute {
    /// Exact mechanism label; it is not an emitted-ISA or qualification claim.
    #[must_use]
    pub const fn identity(self) -> &'static str {
        match self {
            Self::AscendingK if cfg!(target_arch = "wasm32") => "ascending_k_separate_output_lanes",
            Self::AscendingK => "ascending_k_fused_multiply_add_output_lanes",
        }
    }
}

pub(super) fn binary32_storage(payload: &[u8]) -> Result<Vec<f32>, EngineError> {
    let (words, remainder) = payload.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(EngineError::Shape);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(words.len())
        .map_err(|_| EngineError::Allocation)?;
    for word in words {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() {
            return Err(EngineError::NonFinite);
        }
        values.push(value);
    }
    Ok(values)
}

/// A checked dense logical matrix that never stores BF16 elements in four-byte slots.
#[derive(Clone, Debug)]
pub struct LogicalTensor {
    rows: usize,
    columns: usize,
    storage: Storage,
    #[cfg(test)]
    pub(in crate::engine) output_bias: bool,
}

#[derive(Clone, Debug)]
enum Storage {
    BFloat16(Vec<BFloat16>),
    Binary32(Vec<f32>),
}

struct ContractionSelection<'bias> {
    transpose_left: bool,
    transpose_right: bool,
    bias: Option<&'bias [f32]>,
    execution: MatrixProductExecution,
}

impl LogicalTensor {
    /// Projects exact actual compute-store bits into a canonical rank-two TensorPack record.
    ///
    /// # Errors
    /// Refuses a noncanonical name or an unrepresentable record extent.
    pub fn record(&self, name: &str) -> Result<kamerton_tensorpack::TensorRecord, EngineError> {
        use kamerton_contracts::v1::ElementDataType;
        use kamerton_tensorpack::{TensorName, TensorRecord};
        let (dtype, bytes) = match &self.storage {
            Storage::BFloat16(values) => (
                ElementDataType::BFloat16,
                values
                    .iter()
                    .flat_map(|value| value.to_bits().to_le_bytes())
                    .collect(),
            ),
            Storage::Binary32(values) => (
                ElementDataType::Binary32,
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
        };
        Ok(TensorRecord::new(
            TensorName::parse(name)?,
            dtype,
            vec![self.rows as u64, self.columns as u64],
            bytes,
        )?)
    }

    pub(super) fn from_record(
        record: kamerton_tensorpack::TensorRecord,
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
    ) -> Result<Self, EngineError> {
        use kamerton_contracts::v1::ElementDataType;
        if record.dimensions() != [rows as u64, columns as u64] {
            return Err(EngineError::Shape);
        }
        let storage = match (profile, record.data_type()) {
            (ComputeProfile::BFloat16, ElementDataType::BFloat16) => {
                let (words, remainder) = record.payload().as_chunks::<2>();
                if !remainder.is_empty() {
                    return Err(EngineError::Shape);
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(words.len())
                    .map_err(|_| EngineError::Allocation)?;
                for word in words {
                    let bits = u16::from_le_bytes(*word);
                    let value = BFloat16::from_bits(bits);
                    validate_bfloat16_finite(value).map_err(|_| EngineError::NonFinite)?;
                    values.push(value);
                }
                Storage::BFloat16(values)
            }
            (ComputeProfile::Binary32, ElementDataType::Binary32) => {
                Storage::Binary32(binary32_storage(record.payload())?)
            }
            _ => return Err(EngineError::Shape),
        };
        Ok(Self {
            rows,
            columns,
            storage,
            #[cfg(test)]
            output_bias: false,
        })
    }
    /// Rounds a complete fresh candidate once into the selected logical representation.
    ///
    /// # Errors
    /// Refuses invalid extents or nonfinite inputs/results before returning a store.
    pub fn store(
        values: Vec<f32>,
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
    ) -> Result<Self, EngineError> {
        Self::store_owned(
            values,
            rows,
            columns,
            profile,
            false,
            input_store::round_bfloat16_serial,
        )
    }

    /// Returns the immutable logical shape.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    /// Returns actual retained storage bytes, excluding structural metadata.
    #[must_use]
    pub fn byte_count(&self) -> usize {
        match &self.storage {
            Storage::BFloat16(values) => size_of_val(values.as_slice()),
            Storage::Binary32(values) => size_of_val(values.as_slice()),
        }
    }

    /// Reads one checked logical coordinate without materializing another tensor.
    #[must_use]
    pub fn value(&self, row: usize, column: usize) -> Option<f32> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        Some(self.load(row * self.columns + column))
    }

    pub(super) fn load(&self, index: usize) -> f32 {
        // Observe actual reads of the prepared bias store, including inline helper bypasses.
        // This is not a claim to detect arbitrary arithmetic outside this conversion boundary.
        #[cfg(test)]
        if self.output_bias {
            BIAS_READS.with(|count| count.set(count.get() + 1));
        }
        match &self.storage {
            Storage::BFloat16(values) => values[index].to_binary32(),
            Storage::Binary32(values) => values[index],
        }
    }

    pub(super) fn combine_with_execution(
        &self,
        other: &Self,
        profile: ComputeProfile,
        execution: &MatrixProductExecution,
        operation: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<Self, EngineError> {
        if self.shape() != other.shape() {
            return Err(EngineError::Shape);
        }
        let mut values = allocate_values(self.rows * self.columns, 0.0)?;
        self.combine_values_with_execution(other, &mut values, execution, operation)?;
        Self::store_with_execution(values, self.rows, self.columns, profile, false, execution)
    }

    pub(super) fn product(
        &self,
        right: &Self,
        transpose_left: bool,
        transpose_right: bool,
        bias: Option<&[f32]>,
        execution: MatrixProductExecution,
    ) -> Result<Vec<f32>, EngineError> {
        self.multiply(
            right,
            ContractionSelection {
                transpose_left,
                transpose_right,
                bias,
                execution,
            },
        )
    }

    pub(super) fn bfloat16_matrix_view(
        &self,
    ) -> Result<Option<MatrixView<'_, BFloat16>>, crate::kernels::KernelError> {
        match &self.storage {
            Storage::BFloat16(values) => Ok(Some(self.matrix_view(values)?)),
            Storage::Binary32(_) => Ok(None),
        }
    }

    pub(super) fn projection_packed(
        &self,
        weights: &Self,
        packed_weights: Option<&PackedBFloat16Panel>,
        bias: Option<&[f32]>,
        execution: MatrixProductExecution,
    ) -> Result<Vec<f32>, EngineError> {
        if let (Some(packed), Storage::BFloat16(right_values)) = (packed_weights, &weights.storage)
        {
            let right = weights.matrix_view(right_values)?.transpose();
            return Ok(match &self.storage {
                Storage::BFloat16(left) => matrix_product_packed::<SCALAR_OUTPUT_LANES>(
                    self.matrix_view(left)?,
                    right,
                    Some(packed),
                    bias,
                    execution,
                )?,
                Storage::Binary32(left) => matrix_product_packed::<SCALAR_OUTPUT_LANES>(
                    self.matrix_view(left)?,
                    right,
                    Some(packed),
                    bias,
                    execution,
                )?,
            });
        }
        self.multiply(
            weights,
            ContractionSelection {
                transpose_left: false,
                transpose_right: true,
                bias,
                execution,
            },
        )
    }

    fn multiply(
        &self,
        right: &Self,
        selection: ContractionSelection<'_>,
    ) -> Result<Vec<f32>, EngineError> {
        macro_rules! evaluate {
            ($left:expr, $right:expr) => {{
                let left = self.matrix_view($left)?;
                let right = right.matrix_view($right)?;
                evaluate_views(left, right, &selection)?
            }};
        }
        Ok(match (&self.storage, &right.storage) {
            (Storage::BFloat16(left), Storage::BFloat16(right)) => evaluate!(left, right),
            (Storage::BFloat16(left), Storage::Binary32(right)) => evaluate!(left, right),
            (Storage::Binary32(left), Storage::BFloat16(right)) => evaluate!(left, right),
            (Storage::Binary32(left), Storage::Binary32(right)) => evaluate!(left, right),
        })
    }

    fn matrix_view<'values, Element: MatrixElement>(
        &self,
        values: &'values [Element],
    ) -> Result<MatrixView<'values, Element>, crate::kernels::KernelError> {
        MatrixView::from_admitted(
            values,
            crate::kernels::MatrixLayout {
                rows: self.rows,
                columns: self.columns,
                row_stride: self.columns,
                column_stride: 1,
                offset: 0,
            },
        )
    }
}

fn evaluate_views(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    selection: &ContractionSelection<'_>,
) -> Result<Vec<f32>, crate::kernels::KernelError> {
    let ContractionSelection {
        transpose_left,
        transpose_right,
        bias,
        execution,
    } = selection;
    let left = if *transpose_left {
        left.transpose()
    } else {
        left
    };
    let right = if *transpose_right {
        right.transpose()
    } else {
        right
    };
    matrix_product::<SCALAR_OUTPUT_LANES>(left, right, *bias, execution.clone())
}
