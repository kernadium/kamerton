//! Private typed scratch stores. Public prediction owns failure-atomic publication.

use super::{BFloat16, ComputeProfile, EngineError, LogicalTensor, Storage};
use crate::kernels::{MatrixElement, MatrixProductExecution, MatrixView, PackedBFloat16Panel};

pub(in crate::engine) fn allocate_values<Value: Clone>(
    count: usize,
    value: Value,
) -> Result<Vec<Value>, EngineError> {
    count
        .checked_mul(size_of::<Value>())
        .ok_or(EngineError::Shape)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| EngineError::Allocation)?;
    values.resize(count, value);
    Ok(values)
}

impl LogicalTensor {
    #[cfg(test)]
    pub(in crate::engine) fn backing_store(&self) -> usize {
        match &self.storage {
            Storage::Binary32(values) => values.as_ptr() as usize,
            Storage::BFloat16(values) => values.as_ptr() as usize,
        }
    }

    pub(in crate::engine) fn zeros(
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
    ) -> Result<Self, EngineError> {
        let count = rows
            .checked_mul(columns)
            .filter(|_| rows != 0 && columns != 0)
            .ok_or(EngineError::Shape)?;
        let storage = match profile {
            ComputeProfile::Binary32 => Storage::Binary32(allocate_values(count, 0.0)?),
            ComputeProfile::BFloat16 => {
                Storage::BFloat16(allocate_values(count, BFloat16::from_bits(0))?)
            }
        };
        Ok(Self {
            rows,
            columns,
            storage,
            #[cfg(test)]
            output_bias: false,
        })
    }

    pub(in crate::engine) fn require_destination(
        &self,
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
    ) -> Result<(), EngineError> {
        let same_profile = matches!(
            (&self.storage, profile),
            (Storage::Binary32(_), ComputeProfile::Binary32)
                | (Storage::BFloat16(_), ComputeProfile::BFloat16)
        );
        if self.shape() != (rows, columns) || !same_profile {
            return Err(EngineError::Shape);
        }
        Ok(())
    }

    pub(in crate::engine) fn copy_store_from(&mut self, source: &Self) -> Result<(), EngineError> {
        if self.shape() != source.shape() {
            return Err(EngineError::Shape);
        }
        match (&mut self.storage, &source.storage) {
            (Storage::Binary32(output), Storage::Binary32(input)) => output.copy_from_slice(input),
            (Storage::BFloat16(output), Storage::BFloat16(input)) => output.copy_from_slice(input),
            _ => return Err(EngineError::Shape),
        }
        Ok(())
    }

    // Exactly the owning producing-store law, but partial private BF16 writes may remain on error.
    #[cfg(test)]
    pub(in crate::engine) fn store_values(
        &mut self,
        values: &[f32],
        checked_binary32: bool,
    ) -> Result<(), EngineError> {
        if values.len() != self.rows * self.columns {
            return Err(EngineError::Shape);
        }
        match &mut self.storage {
            Storage::Binary32(output) => {
                if !checked_binary32 && values.iter().any(|value| !value.is_finite()) {
                    return Err(EngineError::NonFinite);
                }
                output.copy_from_slice(values);
            }
            Storage::BFloat16(output) => {
                for (destination, value) in output.iter_mut().zip(values) {
                    *destination = super::input_store::round_value(*value)?;
                }
            }
        }
        Ok(())
    }

    pub(in crate::engine) fn store_values_with_execution(
        &mut self,
        values: &[f32],
        checked_binary32: bool,
        execution: &MatrixProductExecution,
    ) -> Result<(), EngineError> {
        if values.len() != self.rows * self.columns {
            return Err(EngineError::Shape);
        }
        match &mut self.storage {
            Storage::Binary32(output) => {
                if !checked_binary32 && values.iter().any(|value| !value.is_finite()) {
                    return Err(EngineError::NonFinite);
                }
                output.copy_from_slice(values);
            }
            Storage::BFloat16(output) => {
                super::input_store::round_bfloat16_into(
                    values,
                    output,
                    self.rows,
                    self.columns,
                    execution,
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::engine) fn combine_values_with_execution(
        &self,
        other: &Self,
        values: &mut [f32],
        execution: &MatrixProductExecution,
        operation: impl Fn(f32, f32) -> f32 + Sync,
    ) -> Result<(), EngineError> {
        if self.shape() != other.shape() || values.len() != self.rows * self.columns {
            return Err(EngineError::Shape);
        }
        let columns = self.columns;
        let plan = super::input_store::elementwise_row_plan(self.rows, columns, execution)?;
        execution.for_each(plan, values, |partition, output| {
            let start = partition.first_row * columns;
            for (offset, value) in output.iter_mut().enumerate() {
                let index = start + offset;
                *value = operation(self.load(index), other.load(index));
            }
        })?;
        Ok(())
    }

    pub(in crate::engine) fn projection_packed_into(
        &self,
        weights: &Self,
        packed_weights: Option<&PackedBFloat16Panel>,
        bias: Option<&[f32]>,
        execution: MatrixProductExecution,
        values: &mut [f32],
    ) -> Result<(), EngineError> {
        match (&self.storage, &weights.storage) {
            (Storage::Binary32(left), Storage::Binary32(right)) => project_into(
                self.matrix_view(left)?,
                weights.matrix_view(right)?,
                bias,
                execution,
                values,
            ),
            (Storage::BFloat16(left), Storage::BFloat16(right)) => {
                crate::kernels::matrix_product_packed_into::<{ super::SCALAR_OUTPUT_LANES }>(
                    self.matrix_view(left)?,
                    weights.matrix_view(right)?.transpose(),
                    packed_weights,
                    bias,
                    execution,
                    values,
                )
            }
            _ => Err(crate::kernels::KernelError::InvalidShape),
        }?;
        Ok(())
    }
}

fn project_into(
    input: MatrixView<'_, impl MatrixElement>,
    weights: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
    values: &mut [f32],
) -> Result<(), crate::kernels::KernelError> {
    crate::kernels::matrix_product_into::<{ super::SCALAR_OUTPUT_LANES }>(
        input,
        weights.transpose(),
        bias,
        execution,
        values,
    )
}
