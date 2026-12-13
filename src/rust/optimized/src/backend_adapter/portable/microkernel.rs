//! Register-blocked ascending-K `pulp::Simd` microkernels preserving exact target rounding.

use crate::kernels::OutputTileBuffer;
use pulp::Simd;

/// Per-lane fused multiply-add on native targets and separate binary32 multiply-add on `wasm32`.
#[inline(always)]
pub(super) fn fma_f32s<Vector: Simd>(
    vector: Vector,
    a: Vector::f32s,
    b: Vector::f32s,
    c: Vector::f32s,
) -> Vector::f32s {
    #[cfg(target_arch = "wasm32")]
    {
        vector.add_f32s(vector.mul_f32s(a, b), c)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        vector.mul_add_f32s(a, b, c)
    }
}

/// Output write geometry and K-block boundary flags for one register micro-tile.
pub(super) struct MicroTileTarget<'tile, 'output, 'bias> {
    pub(super) output: &'tile mut OutputTileBuffer<'output, f32>,
    pub(super) output_columns: usize,
    pub(super) row_offset: usize,
    pub(super) col_offset: usize,
    pub(super) active_rows: usize,
    pub(super) active_cols: usize,
    pub(super) first_k: bool,
    pub(super) bias: Option<&'bias [f32]>,
}

/// Evaluates an `MR × (2 * LANES)` ascending-K micro-tile in register accumulators.
#[inline(always)]
pub(super) fn run_microkernel<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    a_micro: &[f32],
    b_micro: &[f32],
    target: &mut MicroTileTarget<'_, '_, '_>,
) {
    let mut acc = load_initial_pair::<MR, LANES, Vector>(vector, target);
    let (b_vecs, _) = Vector::as_simd_f32s(b_micro);
    for (a_k, b_pair) in a_micro
        .as_chunks::<MR>()
        .0
        .iter()
        .zip(b_vecs.as_chunks::<2>().0)
    {
        let (b0, b1) = (b_pair[0], b_pair[1]);
        for row in 0..MR {
            step_row_pair(vector, a_k[row], b0, b1, &mut acc[row]);
        }
    }
    store_final_pair::<MR, LANES, Vector>(vector, &acc, target);
}

#[inline(always)]
fn step_row_pair<Vector: Simd>(
    vector: Vector,
    scale: f32,
    b0: Vector::f32s,
    b1: Vector::f32s,
    acc: &mut [Vector::f32s; 2],
) {
    let a = vector.splat_f32s(scale);
    acc[0] = fma_f32s(vector, a, b0, acc[0]);
    acc[1] = fma_f32s(vector, a, b1, acc[1]);
}

#[inline(always)]
fn load_initial_pair<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    target: &mut MicroTileTarget<'_, '_, '_>,
) -> [[Vector::f32s; 2]; MR] {
    let zero = vector.splat_f32s(0.0);
    let mut acc = [[zero; 2]; MR];
    if target.first_k {
        return acc;
    }
    let first_half = target.active_cols.min(LANES);
    let second_half = target.active_cols.saturating_sub(LANES);
    for (row, slot) in acc.iter_mut().take(target.active_rows).enumerate() {
        let line = target
            .output
            .row_mut(target.row_offset + row, target.output_columns);
        let segment = &line[target.col_offset..target.col_offset + target.active_cols];
        slot[0] = vector.partial_load_f32s(&segment[..first_half]);
        if second_half > 0 {
            slot[1] = vector.partial_load_f32s(&segment[LANES..LANES + second_half]);
        }
    }
    acc
}

#[inline(always)]
fn store_final_pair<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    acc: &[[Vector::f32s; 2]; MR],
    target: &mut MicroTileTarget<'_, '_, '_>,
) {
    let first_half = target.active_cols.min(LANES);
    let second_half = target.active_cols.saturating_sub(LANES);
    let bias_pair = target.bias.map(|values| {
        let slice = &values[target.col_offset..target.col_offset + target.active_cols];
        let b0 = vector.partial_load_f32s(&slice[..first_half]);
        let b1 = if second_half > 0 {
            vector.partial_load_f32s(&slice[LANES..LANES + second_half])
        } else {
            vector.splat_f32s(0.0)
        };
        (b0, b1)
    });
    for (row, pair) in acc.iter().take(target.active_rows).enumerate() {
        let (v0, v1) = match bias_pair {
            Some((b0, b1)) => (vector.add_f32s(pair[0], b0), vector.add_f32s(pair[1], b1)),
            None => (pair[0], pair[1]),
        };
        let line = target
            .output
            .row_mut(target.row_offset + row, target.output_columns);
        let segment = &mut line[target.col_offset..target.col_offset + target.active_cols];
        store_pair_into::<LANES, Vector>(vector, v0, v1, first_half, second_half, segment);
    }
}

/// Writes two vector accumulators into `segment` (exact length `first_half + second_half`).
#[inline(always)]
pub(super) fn store_pair_into<const LANES: usize, Vector: Simd>(
    vector: Vector,
    v0: Vector::f32s,
    v1: Vector::f32s,
    first_half: usize,
    second_half: usize,
    segment: &mut [f32],
) {
    vector.partial_store_f32s(&mut segment[..first_half], v0);
    if second_half > 0 {
        vector.partial_store_f32s(&mut segment[LANES..LANES + second_half], v1);
    }
}
