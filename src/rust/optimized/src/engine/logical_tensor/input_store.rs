//! Producing-store law: owned FP32 adopts its allocation; BF16 rounds into two-byte storage.

use super::{
    BFloat16, ComputeProfile, EngineError, LogicalTensor, Storage,
    direct_round_binary64_to_bfloat16_bits, validate_bfloat16_finite,
};
use crate::kernels::{
    MatrixProductExecution, OutputTilePlan, OutputTileValues, RowPartitionPlan, RowPartitionValues,
};
use std::sync::atomic::{AtomicBool, Ordering};

// Derived: 256 elements (1 KiB f32 source, 512 B BF16 destination) aligns per-worker column
// strips above single-cache-line boundaries while allowing 1D and 2D parameter tensors to split
// across physical cores without changing per-element direct binary64-to-BF16 rounding.
const BFLOAT16_ROUNDING_COLUMN_ALIGNMENT: usize = 256;

// Derived: 8,192 elements (32 KiB f32 / 16 KiB BF16) keeps per-core row strips above worker
// dispatch overhead while scaling multi-row non-projection kernels across all physical cores.
// Single-row (batch-1) inputs always resolve to 1 partition with zero pool dispatch.
pub(in crate::engine) const ELEMENTWISE_MINIMUM_WORK_PER_WORKER: usize = 8_192;

pub(in crate::engine) fn elementwise_row_plan(
    rows: usize,
    columns: usize,
    execution: &MatrixProductExecution,
) -> Result<RowPartitionPlan, EngineError> {
    let total_work = rows.checked_mul(columns).ok_or(EngineError::Shape)?;
    Ok(RowPartitionPlan::new(RowPartitionValues {
        rows,
        columns,
        workers: execution.workers,
        total_work,
        minimum_work: execution
            .minimum_work_per_worker
            .min(ELEMENTWISE_MINIMUM_WORK_PER_WORKER),
        row_alignment: 1,
    })?)
}

pub(in crate::engine) fn round_bfloat16_into(
    values: &[f32],
    output: &mut [BFloat16],
    rows: usize,
    columns: usize,
    execution: &MatrixProductExecution,
) -> Result<(), EngineError> {
    let plan = elementwise_row_plan(rows, columns, execution)?;
    if plan.partition_count() <= 1 {
        for (destination, value) in output.iter_mut().zip(values) {
            *destination = round_value(*value)?;
        }
        return Ok(());
    }
    let nonfinite = AtomicBool::new(false);
    execution.for_each(plan, output, |partition, destination| {
        let start = partition.first_row * columns;
        for (slot, &value) in destination.iter_mut().zip(&values[start..]) {
            match round_value(value) {
                Ok(converted) => *slot = converted,
                Err(_) => {
                    nonfinite.store(true, Ordering::Relaxed);
                    return;
                }
            }
        }
    })?;
    if nonfinite.load(Ordering::Relaxed) {
        return Err(EngineError::NonFinite);
    }
    Ok(())
}

impl LogicalTensor {
    pub(in crate::engine) fn store_slice_with_execution(
        values: &[f32],
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
        execution: &MatrixProductExecution,
    ) -> Result<Self, EngineError> {
        if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(values.len()) {
            return Err(EngineError::Shape);
        }
        let storage = match profile {
            ComputeProfile::Binary32 => {
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(EngineError::NonFinite);
                }
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(values.len())
                    .map_err(|_| EngineError::Allocation)?;
                owned.extend_from_slice(values);
                Storage::Binary32(owned)
            }
            ComputeProfile::BFloat16 => {
                Storage::BFloat16(round_bfloat16_parallel(values, rows, columns, execution)?)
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

    pub(in crate::engine) fn store_with_execution(
        values: Vec<f32>,
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
        checked_binary32: bool,
        execution: &MatrixProductExecution,
    ) -> Result<Self, EngineError> {
        Self::store_owned(values, rows, columns, profile, checked_binary32, |source| {
            let mut rounded = super::allocate_values(source.len(), BFloat16::from_bits(0))?;
            round_bfloat16_into(source, &mut rounded, rows, columns, execution)?;
            Ok(rounded)
        })
    }

    pub(super) fn store_owned(
        values: Vec<f32>,
        rows: usize,
        columns: usize,
        profile: ComputeProfile,
        checked_binary32: bool,
        round_bfloat16: impl FnOnce(&[f32]) -> Result<Vec<BFloat16>, EngineError>,
    ) -> Result<Self, EngineError> {
        if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(values.len()) {
            return Err(EngineError::Shape);
        }
        let storage = match profile {
            ComputeProfile::Binary32 => {
                if !checked_binary32 && values.iter().any(|value| !value.is_finite()) {
                    return Err(EngineError::NonFinite);
                }
                Storage::Binary32(values)
            }
            ComputeProfile::BFloat16 => Storage::BFloat16(round_bfloat16(&values)?),
        };
        Ok(Self {
            rows,
            columns,
            storage,
            #[cfg(test)]
            output_bias: false,
        })
    }
}

pub(super) fn round_bfloat16_serial(values: &[f32]) -> Result<Vec<BFloat16>, EngineError> {
    let mut rounded = Vec::new();
    rounded
        .try_reserve_exact(values.len())
        .map_err(|_| EngineError::Allocation)?;
    for &value in values {
        rounded.push(round_value(value)?);
    }
    Ok(rounded)
}

pub(super) fn round_value(value: f32) -> Result<BFloat16, EngineError> {
    let bits = direct_round_binary64_to_bfloat16_bits(f64::from(value));
    let stored = BFloat16::from_bits(bits);
    validate_bfloat16_finite(stored).map_err(|_| EngineError::NonFinite)?;
    Ok(stored)
}

fn round_bfloat16_parallel(
    values: &[f32],
    rows: usize,
    columns: usize,
    execution: &MatrixProductExecution,
) -> Result<Vec<BFloat16>, EngineError> {
    let mut rounded = super::allocate_values(values.len(), BFloat16::from_bits(0))?;
    let plan = OutputTilePlan::new(OutputTileValues {
        rows,
        columns,
        workers: execution.workers,
        total_work: values.len(),
        minimum_work: execution.minimum_work_per_worker,
        row_alignment: 1,
        column_alignment: BFLOAT16_ROUNDING_COLUMN_ALIGNMENT,
    })?;
    let nonfinite = AtomicBool::new(false);
    execution.try_for_each_tile(
        plan,
        &mut rounded,
        |_| Ok(()),
        |tile, (), destination| {
            for local_row in 0..tile.row_count {
                let source_start = (tile.first_row + local_row) * columns + tile.first_column;
                let source_row = &values[source_start..source_start + tile.column_count];
                let destination_row = destination.row_mut(local_row, tile.column_count);
                for (slot, &value) in destination_row.iter_mut().zip(source_row) {
                    match round_value(value) {
                        Ok(converted) => *slot = converted,
                        Err(_) => {
                            nonfinite.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
        },
    )?;
    if nonfinite.load(Ordering::Relaxed) {
        return Err(EngineError::NonFinite);
    }
    Ok(rounded)
}
