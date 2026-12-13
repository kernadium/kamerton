//! Eight independent row accumulators retain the output-axis microkernel shape.
//!
//! derived: accumulate_tile. Named arrays
//! retain independent outputs; explicit backend arithmetic owns any ISA instruction claim.
//! The lane count is a compile-target input to the calling route, never a host guess.

use super::OutputLaneArithmetic;
use super::{MatrixElement, MatrixView};

// derived: eight independent row accumulators preserve the inherited output tile
// geometry. Changing lane primitives never groups or reorders contractions.
pub(super) const TILE_ROWS: usize = 8;

pub(super) struct ScalarLanes;

impl<const LANES: usize> OutputLaneArithmetic<LANES> for ScalarLanes {
    type Vector = [f32; LANES];
    #[inline(always)]
    fn zero(&self) -> Self::Vector {
        [0.0; LANES]
    }
    #[inline(always)]
    fn load(&self, values: &[f32; LANES]) -> Self::Vector {
        *values
    }
    #[inline(always)]
    fn accumulate_product(
        &self,
        scale: f32,
        strip: Self::Vector,
        mut sum: Self::Vector,
        active: usize,
    ) -> Self::Vector {
        // Keep inactive tail lanes untouched on both arithmetic routes.
        for (value, operand) in sum.iter_mut().zip(strip).take(active) {
            #[cfg(target_arch = "wasm32")]
            {
                *value += scale * operand;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                *value = scale.mul_add(operand, *value);
            }
        }
        sum
    }
    #[inline(always)]
    fn values(&self, vector: Self::Vector) -> [f32; LANES] {
        vector
    }
}

#[inline(always)]
pub(super) fn accumulate_lanes<const LANES: usize, Arithmetic: OutputLaneArithmetic<LANES>>(
    arithmetic: &Arithmetic,
    left: MatrixView<'_, impl MatrixElement>,
    right: MatrixView<'_, impl MatrixElement>,
    first_row: usize,
    first_column: usize,
    rows: usize,
    columns: usize,
) -> [Arithmetic::Vector; TILE_ROWS] {
    // contract: zero is the additive identity before the first product; no rounded
    // activation or intermediate result is stored inside the contraction.
    // Named independent accumulators let the concrete SIMD monomorphization retain
    // registers across K; no dynamically indexed accumulator array lives in the loop.
    let [
        mut row0,
        mut row1,
        mut row2,
        mut row3,
        mut row4,
        mut row5,
        mut row6,
        mut row7,
    ] = [arithmetic.zero(); TILE_ROWS];
    let mut accumulate = |shared_index, strip| {
        // The target owns rounding; every lane contracts in ascending K order.
        macro_rules! accumulate_row {
            ($row:literal, $sum:ident) => {
                if rows > $row {
                    $sum = arithmetic.accumulate_product(
                        left.load(first_row + $row, shared_index),
                        strip,
                        $sum,
                        columns,
                    );
                }
            };
        }
        accumulate_row!(0, row0);
        accumulate_row!(1, row1);
        accumulate_row!(2, row2);
        accumulate_row!(3, row3);
        accumulate_row!(4, row4);
        accumulate_row!(5, row5);
        accumulate_row!(6, row6);
        accumulate_row!(7, row7);
    };
    let weights = right.transpose();
    let mut weight_rows = [&[][..]; LANES];
    let contiguous_tile = right.contiguous_contraction()
        && weight_rows[..columns]
            .iter_mut()
            .enumerate()
            .all(|(lane, row)| {
                let Some(values) = weights.contiguous_strip(first_column + lane, 0, left.columns())
                else {
                    return false;
                };
                *row = values;
                true
            });
    if contiguous_tile {
        // Projection weights are stored output-major. Borrow adjacent contraction terms
        // from each weight row, then feed the lanes in the original ascending order.
        const WEIGHT_BLOCK: usize = 8;
        for start in (0..left.columns()).step_by(WEIGHT_BLOCK) {
            let terms = (left.columns() - start).min(WEIGHT_BLOCK);
            let mut strips = [[0.0; LANES]; WEIGHT_BLOCK];
            for (lane, row) in weight_rows[..columns].iter().enumerate() {
                for (strip, value) in strips.iter_mut().zip(&row[start..start + terms]) {
                    strip[lane] = value.binary32();
                }
            }
            for (term, strip) in strips.iter().take(terms).enumerate() {
                accumulate(start + term, arithmetic.load(strip));
            }
        }
    } else {
        for shared_index in 0..left.columns() {
            accumulate(
                shared_index,
                arithmetic.read_strip(right, shared_index, first_column, columns),
            );
        }
    }
    [row0, row1, row2, row3, row4, row5, row6, row7]
}
