//! Joined disjoint-output GEMM over declared views, with fused optional head bias.

use super::output_tile::{ScalarLanes, TILE_ROWS};
use super::{
    KernelError, MatrixElement, MatrixView, OutputPartition, OutputTileBuffer, OutputTilePartition,
    OutputTilePlan, OutputTileValues, PackedBFloat16Panel, PackedBFloat16Slice, PartitionExecutor,
    RowPartitionPlan,
};
use kamerton_dtypes::BFloat16;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Caller-resolved scheduling inputs, with no provider or dtype admission policy.
#[derive(Clone, Debug)]
pub struct MatrixProductExecution {
    /// Explicit positive maximum number of scoped workers.
    pub workers: usize,
    /// Explicit positive work threshold before an additional worker is affordable.
    pub minimum_work_per_worker: usize,
    /// Explicit scoped executor, or the original per-operation scoped-thread mechanism.
    pub executor: Option<Arc<dyn PartitionExecutor>>,
    /// Explicit output-axis backend, absent for the original scalar mechanism.
    pub output_lanes: Option<Arc<dyn super::OutputLaneEvaluator>>,
    /// Per-owner completion witness, advanced only by a successful actual matrix operation.
    pub completed_products: Option<Arc<std::sync::atomic::AtomicU64>>,
}

impl MatrixProductExecution {
    pub(super) fn record_product_completion(&self) {
        if let Some(completed) = &self.completed_products {
            completed.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn require_lanes(&self, lanes: usize) -> Result<(), KernelError> {
        if lanes == 0
            || self.workers == 0
            || self.minimum_work_per_worker == 0
            || self.output_lanes.as_ref().is_some_and(|backend| {
                if backend.mechanism() == super::OutputLaneMechanism::Portable {
                    !matches!(backend.lanes(), 1 | 4 | 8 | 16)
                } else {
                    backend.lanes() != lanes
                }
            })
        {
            return Err(KernelError::InvalidExecution);
        }
        Ok(())
    }
    /// Applies one resolved partition plan without changing any operator arithmetic.
    ///
    /// # Errors
    /// Refuses a worker-count mismatch, storage/allocation or joined worker failure.
    pub fn for_each<Element: Send>(
        &self,
        plan: RowPartitionPlan,
        output: &mut [Element],
        body: impl Fn(OutputPartition, &mut [Element]) + Send + Sync,
    ) -> Result<(), KernelError> {
        match &self.executor {
            Some(executor) if executor.workers() == self.workers => {
                plan.for_each_with_executor(output, body, executor.as_ref())
            }
            Some(_) => Err(KernelError::InvalidExecution),
            None => plan.for_each(output, body),
        }
    }

    /// Applies one resolved row, column, or 2D tile plan without changing operator arithmetic.
    ///
    /// # Errors
    /// Refuses worker-count mismatch, preparation, storage, allocation, or joined worker failure.
    pub fn try_for_each_tile<Element: Send, State: Send>(
        &self,
        plan: OutputTilePlan,
        output: &mut [Element],
        prepare: impl FnMut(OutputTilePartition) -> Result<State, KernelError>,
        body: impl Fn(OutputTilePartition, State, &mut OutputTileBuffer<'_, Element>) + Send + Sync,
    ) -> Result<(), KernelError> {
        let executor = match &self.executor {
            Some(executor) if executor.workers() == self.workers => Some(executor.as_ref()),
            Some(_) => return Err(KernelError::InvalidExecution),
            None => None,
        };
        plan.try_for_each_with_executor(output, prepare, body, executor)
    }
}

struct TileOperands<'values, Element: MatrixElement> {
    right: MatrixView<'values, Element>,
    packed: Option<PackedBFloat16Slice<'values>>,
    bias: Option<&'values [f32]>,
}

/// Evaluates `left * right + optional column bias` in binary32 in ascending contraction order.
///
/// Outputs have disjoint thread ownership and ascending contraction order, including
/// tile tails. View reads retain their original addressing: no implicit packing or
/// transpose is performed. Each head bias is added to the wide dot product before
/// the result's sole binary32 store. A later BF16 facade rounds this wide result once.
/// `LANES` controls compile-target unrolling; it does not attest vector instructions.
/// Bias is a raw caller-owned slice, not part of either finite-admitted matrix view;
/// this public entry therefore admits its finite domain before scheduling any job.
///
/// # Errors
/// Refuses shape, addressing, execution, allocation and nonfinite failures. The fresh
/// candidate is discarded on error; neither borrowed operand is ever mutated.
pub fn matrix_product<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
) -> Result<Vec<f32>, KernelError> {
    allocate_product::<LANES>(left, right, None, bias, execution)
}

/// Private scratch writer: a failed execution may leave partial destination values.
pub(crate) fn matrix_product_into<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
    destination: &mut [f32],
) -> Result<(), KernelError> {
    execute_product_into::<LANES>(left, right, None, bias, execution, destination)
}

/// Evaluates `left * right + optional bias` reusing an optional generation-owned packed BF16 panel.
pub(crate) fn matrix_product_packed<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, BFloat16>,
    packed_right: Option<&PackedBFloat16Panel>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
) -> Result<Vec<f32>, KernelError> {
    allocate_product::<LANES>(left, right, packed_right, bias, execution)
}

/// Private scratch writer reusing an optional generation-owned packed BF16 panel.
pub(crate) fn matrix_product_packed_into<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, BFloat16>,
    packed_right: Option<&PackedBFloat16Panel>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
    destination: &mut [f32],
) -> Result<(), KernelError> {
    execute_product_into::<LANES>(left, right, packed_right, bias, execution, destination)
}

fn allocate_product<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    packed_right: Option<&PackedBFloat16Panel>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
) -> Result<Vec<f32>, KernelError> {
    let (element_count, plan) =
        prepare_product::<LANES>(left, right, bias, &execution, packed_right)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(element_count)
        .map_err(|_| KernelError::Allocation)?;
    result.resize(element_count, 0.0);
    execute_product::<LANES>(
        left,
        right,
        packed_right,
        bias,
        execution,
        plan,
        &mut result,
    )?;
    Ok(result)
}

fn execute_product_into<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    packed_right: Option<&PackedBFloat16Panel>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
    destination: &mut [f32],
) -> Result<(), KernelError> {
    let (element_count, plan) =
        prepare_product::<LANES>(left, right, bias, &execution, packed_right)?;
    if destination.len() != element_count {
        return Err(KernelError::InvalidShape);
    }
    execute_product::<LANES>(
        left,
        right,
        packed_right,
        bias,
        execution,
        plan,
        destination,
    )
}

fn prepare_product<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    execution: &MatrixProductExecution,
    packed_right: Option<&PackedBFloat16Panel>,
) -> Result<(usize, OutputTilePlan), KernelError> {
    execution.require_lanes(LANES)?;
    if left.columns() != right.rows() || bias.is_some_and(|values| values.len() != right.columns())
    {
        return Err(KernelError::InvalidShape);
    }
    if packed_right
        .is_some_and(|panel| panel.rows() != right.rows() || panel.columns() != right.columns())
    {
        return Err(KernelError::InvalidShape);
    }
    if bias.is_some_and(|values| values.iter().any(|value| !value.is_finite())) {
        return Err(KernelError::NonFinite);
    }
    let element_count = left
        .rows()
        .checked_mul(right.columns())
        .ok_or(KernelError::AddressOverflow)?;
    let work = element_count
        .checked_mul(left.columns())
        .ok_or(KernelError::AddressOverflow)?;
    let column_alignment = packed_right
        .map(PackedBFloat16Panel::panel_width)
        .unwrap_or_else(|| {
            execution
                .output_lanes
                .as_ref()
                .map_or(LANES, |backend| backend.lanes())
        });
    let plan = OutputTilePlan::new(OutputTileValues {
        rows: left.rows(),
        columns: right.columns(),
        workers: execution.workers,
        total_work: work,
        minimum_work: execution.minimum_work_per_worker,
        row_alignment: TILE_ROWS,
        column_alignment,
    })?;
    Ok((element_count, plan))
}

fn execute_product<const LANES: usize>(
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    packed_right: Option<&PackedBFloat16Panel>,
    bias: Option<&[f32]>,
    execution: MatrixProductExecution,
    plan: OutputTilePlan,
    result: &mut [f32],
) -> Result<(), KernelError> {
    let non_finite = AtomicBool::new(false);
    let tile_error = Mutex::new(None);
    execution.try_for_each_tile(
        plan,
        result,
        |tile| {
            let right_slice = slice_right(right, tile)?;
            let packed = packed_right
                .and_then(|panel| panel.slice_columns(tile.first_column, tile.column_count));
            let bias_slice = slice_bias(bias, tile)?;
            Ok(TileOperands {
                right: right_slice,
                packed,
                bias: bias_slice,
            })
        },
        |tile, operands, output| {
            let outcome =
                evaluate_tile::<LANES, _, _>(&execution, left, tile.first_row, operands, output);
            record_tile_outcome(outcome, output, tile.column_count, &non_finite, &tile_error);
        },
    )?;
    finish_product_tiles(tile_error, &non_finite, &execution)
}

fn evaluate_tile<const LANES: usize, Left: MatrixElement, Right: MatrixElement>(
    execution: &MatrixProductExecution,
    left: MatrixView<'_, Left>,
    first_row: usize,
    operands: TileOperands<'_, Right>,
    output: &mut OutputTileBuffer<'_, f32>,
) -> Result<(), KernelError> {
    let Some(lanes) = &execution.output_lanes else {
        super::output_lanes::evaluate_output_views::<LANES, _>(
            &ScalarLanes,
            left,
            operands.right,
            operands.bias,
            first_row,
            output,
        );
        return Ok(());
    };
    let right_operand = MatrixElement::operand(operands.right);
    match (operands.packed, right_operand) {
        (Some(packed), super::MatrixOperand::BFloat16(fallback)) => lanes.evaluate_packed(
            MatrixElement::operand(left),
            packed,
            fallback,
            operands.bias,
            first_row,
            output,
        ),
        _ => lanes.evaluate(
            MatrixElement::operand(left),
            right_operand,
            operands.bias,
            first_row,
            output,
        ),
    }
}

fn record_tile_outcome(
    outcome: Result<(), KernelError>,
    output: &mut OutputTileBuffer<'_, f32>,
    column_count: usize,
    non_finite: &AtomicBool,
    tile_error: &Mutex<Option<KernelError>>,
) {
    match outcome {
        Ok(()) => record_non_finite_tile(output, column_count, non_finite),
        Err(error) => {
            let mut slot = tile_error.lock().unwrap_or_else(PoisonError::into_inner);
            slot.get_or_insert(error);
        }
    }
}

fn finish_product_tiles(
    tile_error: Mutex<Option<KernelError>>,
    non_finite: &AtomicBool,
    execution: &MatrixProductExecution,
) -> Result<(), KernelError> {
    if let Some(error) = tile_error
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(error);
    }
    if non_finite.load(Ordering::Relaxed) {
        return Err(KernelError::NonFinite);
    }
    execution.record_product_completion();
    Ok(())
}

fn slice_right<Element: MatrixElement>(
    right: MatrixView<'_, Element>,
    tile: OutputTilePartition,
) -> Result<MatrixView<'_, Element>, KernelError> {
    if tile.first_column == 0 && tile.column_count == right.columns() {
        Ok(right)
    } else {
        right.slice_columns(tile.first_column, tile.column_count)
    }
}

fn slice_bias(
    bias: Option<&[f32]>,
    tile: OutputTilePartition,
) -> Result<Option<&[f32]>, KernelError> {
    match bias {
        Some(values) => Ok(Some(
            values
                .get(tile.first_column..tile.first_column + tile.column_count)
                .ok_or(KernelError::StorageExtent)?,
        )),
        None => Ok(None),
    }
}

fn record_non_finite_tile(
    output: &mut OutputTileBuffer<'_, f32>,
    column_count: usize,
    non_finite: &AtomicBool,
) {
    let rows = output.row_count(column_count);
    for local_row in 0..rows {
        if output
            .row_mut(local_row, column_count)
            .iter()
            .any(|value| !value.is_finite())
        {
            non_finite.store(true, Ordering::Relaxed);
            return;
        }
    }
}

pub(super) fn with_bias(value: f32, bias: Option<&[f32]>, column: usize) -> f32 {
    match bias {
        Some(values) => value + values[column],
        None => value,
    }
}
