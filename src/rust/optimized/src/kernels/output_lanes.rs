//! Kernel-owned output-axis arithmetic and backend invocation ports.

use super::output_tile::TILE_ROWS;
use super::{KernelError, MatrixElement, MatrixView, OutputTileBuffer};

/// Derived: retain rust_optimized's sixteen scalar output columns, not an ISA width.
/// Changing this unrolling changes loop overhead, not ascending-K association;
/// a performance claim requires a same-route harness comparison.
pub const SCALAR_OUTPUT_LANES: usize = 16;

/// Borrowed typed logical addressing; the backend dispatches once, not per operand load.
#[derive(Clone, Copy, Debug)]
pub enum MatrixOperand<'values> {
    /// Admitted binary32 storage without packing or copies.
    Binary32(MatrixView<'values, f32>),
    /// Admitted BF16 storage widened at each concrete register load.
    BFloat16(MatrixView<'values, kamerton_dtypes::BFloat16>),
}

/// Exact arithmetic implementation selected through the output-lane port.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputLaneMechanism {
    /// Explicit scalar control, never a vector implementation claim.
    Scalar,
    /// Architecture-selected operations; physical width one explicitly means scalar.
    Portable,
}

/// Lane-local binary32 operations; no contraction-axis reassociation.
pub trait OutputLaneArithmetic<const LANES: usize> {
    /// Independent output accumulators, not reduced across lanes.
    type Vector: Copy;
    /// Binary32 additive identity in each lane.
    fn zero(&self) -> Self::Vector;
    /// One bounded register operand strip, never a packed tensor.
    fn load(&self, values: &[f32; LANES]) -> Self::Vector;
    /// Loads existing contiguous binary32 storage, including an exact logical tail.
    #[inline(always)]
    fn contiguous(&self, values: &[f32]) -> Self::Vector {
        self.load(&std::array::from_fn(|lane| {
            values.get(lane).copied().unwrap_or(0.0)
        }))
    }
    /// Preserves typed strided/BF16 addressing, or borrows the existing binary32 strip.
    #[inline(always)]
    fn read_strip(
        &self,
        view: MatrixView<'_, impl MatrixElement>,
        row: usize,
        column: usize,
        count: usize,
    ) -> Self::Vector {
        if let Some(values) = view.contiguous_strip(row, column, count) {
            if let Some(binary32) = MatrixElement::binary32_storage(values) {
                return self.contiguous(binary32);
            }
            let mut widened = [0.0; LANES];
            for (lane, value) in widened.iter_mut().zip(values) {
                *lane = value.binary32();
            }
            return self.load(&widened);
        }
        self.load(&std::array::from_fn(|lane| {
            if lane < count {
                view.load(row, column + lane)
            } else {
                0.0
            }
        }))
    }
    /// Accumulates one product per lane: separate binary32 operations on wasm32, fused elsewhere.
    fn accumulate_product(
        &self,
        scale: f32,
        strip: Self::Vector,
        sum: Self::Vector,
        active: usize,
    ) -> Self::Vector;
    /// Extracts final wide values after the last contraction term.
    fn values(&self, vector: Self::Vector) -> [f32; LANES];
}

/// Backend implementation of the shared output-axis traversal.
pub trait OutputLaneEvaluator: std::fmt::Debug + Send + Sync {
    /// Actual implementation identity; an admitted route may not substitute another kind.
    fn mechanism(&self) -> OutputLaneMechanism;
    /// Explicit physical output-lane width.
    fn lanes(&self) -> usize;
    /// Evaluates validated disjoint output tiles with ascending-K arithmetic.
    ///
    /// # Errors
    /// Refuses worker-local scratch allocation failure without aborting the process.
    fn evaluate(
        &self,
        left: MatrixOperand<'_>,
        right: MatrixOperand<'_>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError>;
    /// Preferred pre-packed BF16 column-strip width, if this evaluator supports packed weight panels.
    fn packed_panel_width(&self) -> Option<usize> {
        None
    }
    /// Evaluates a tile against a pre-packed BF16 weight slice with exact ascending-K arithmetic.
    ///
    /// # Errors
    /// Refuses worker-local scratch allocation failure without aborting the process.
    fn evaluate_packed(
        &self,
        left: MatrixOperand<'_>,
        _right_packed: super::PackedBFloat16Slice<'_>,
        right_fallback: MatrixView<'_, kamerton_dtypes::BFloat16>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        self.evaluate(
            left,
            MatrixOperand::BFloat16(right_fallback),
            bias,
            first_row,
            output,
        )
    }
}

/// Explicit scalar output-axis control for isolating owned-pool scheduling from ISA.
/// It uses the target's lane arithmetic and traversal, never a narrower SIMD substitute.
#[derive(Debug)]
pub struct ScalarOutputLanes;

impl OutputLaneEvaluator for ScalarOutputLanes {
    fn mechanism(&self) -> OutputLaneMechanism {
        OutputLaneMechanism::Scalar
    }

    fn lanes(&self) -> usize {
        SCALAR_OUTPUT_LANES
    }

    fn evaluate(
        &self,
        left: MatrixOperand<'_>,
        right: MatrixOperand<'_>,
        bias: Option<&[f32]>,
        first_row: usize,
        output: &mut OutputTileBuffer<'_, f32>,
    ) -> Result<(), KernelError> {
        evaluate_output_lanes::<SCALAR_OUTPUT_LANES, _>(
            &super::output_tile::ScalarLanes,
            left,
            right,
            bias,
            first_row,
            output,
        );
        Ok(())
    }
}

/// Shared scalar/SIMD traversal, with post-contraction bias and a single output store.
/// Callers admit finite operands/bias, validate addressing, positive lane width and
/// tile output geometry, and check produced outputs. This infallible arithmetic
/// port is not an independent admission boundary; `matrix_product` owns those checks.
#[inline(always)]
pub fn evaluate_output_lanes<const LANES: usize, Arithmetic: OutputLaneArithmetic<LANES>>(
    arithmetic: &Arithmetic,
    left: MatrixOperand<'_>,
    right: MatrixOperand<'_>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) {
    // The four dtype cases select concrete views before K. Neither addressing nor
    // widening is erased in the hot loop. Current-source emitted-code custody is
    // required independently; this dispatch alone makes no instruction-cost claim.
    match (left, right) {
        (MatrixOperand::Binary32(left), MatrixOperand::Binary32(right)) => {
            evaluate_output_views(arithmetic, left, right, bias, first_row, output)
        }
        (MatrixOperand::Binary32(left), MatrixOperand::BFloat16(right)) => {
            evaluate_output_views(arithmetic, left, right, bias, first_row, output)
        }
        (MatrixOperand::BFloat16(left), MatrixOperand::Binary32(right)) => {
            evaluate_output_views(arithmetic, left, right, bias, first_row, output)
        }
        (MatrixOperand::BFloat16(left), MatrixOperand::BFloat16(right)) => {
            evaluate_output_views(arithmetic, left, right, bias, first_row, output)
        }
    }
}

#[inline(always)]
pub(super) fn evaluate_output_views<const LANES: usize, Arithmetic: OutputLaneArithmetic<LANES>>(
    arithmetic: &Arithmetic,
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) {
    let output_columns = right.columns();
    let rows = output.row_count(output_columns);
    for local_row in (0..rows).step_by(TILE_ROWS) {
        let tile_rows = (rows - local_row).min(TILE_ROWS);
        for column in (0..output_columns).step_by(LANES) {
            let columns = (output_columns - column).min(LANES);
            let tile = super::output_tile::accumulate_lanes(
                arithmetic,
                left,
                right,
                first_row + local_row,
                column,
                tile_rows,
                columns,
            );
            for (row, vector) in tile.into_iter().take(tile_rows).enumerate() {
                let destination =
                    &mut output.row_mut(local_row + row, output_columns)[column..column + columns];
                for (lane, value) in arithmetic
                    .values(vector)
                    .into_iter()
                    .take(columns)
                    .enumerate()
                {
                    destination[lane] =
                        super::matrix_product::with_bias(value, bias, column + lane);
                }
            }
        }
    }
}
