//! L2-blocked FP32 micro-panel GEMM and streaming single-row packed BF16 evaluation over `pulp`.

use std::cell::RefCell;

use kamerton_dtypes::BFloat16;
use pulp::Simd;

use crate::kernels::{KernelError, MatrixOperand, OutputTileBuffer, PackedBFloat16Slice};

use super::microkernel::{MicroTileTarget, fma_f32s, run_microkernel, store_pair_into};
use super::panel_pack::{
    RightSource, load_single_row, operand_columns, pack_a_panel, pack_b_panel,
};

/// Row cache block (divisible by micro-tile heights 8, 6, and 4).
const MC: usize = 96;
/// Contraction cache block (strictly ascending K; `96 * 256 * 4 = 96 KiB` A panel).
const KC: usize = 256;
/// Column cache block (divisible by panel widths 32, 16, 8, and 2; `256 * 128 * 4 = 128 KiB` B panel).
const NC: usize = 128;

#[derive(Default)]
struct PanelScratch {
    a_pack: Vec<f32>,
    b_pack: Vec<f32>,
}

impl PanelScratch {
    fn prepare(&mut self, a_len: usize, b_len: usize) -> Result<(), KernelError> {
        try_reserve_scratch(&mut self.a_pack, a_len)?;
        try_reserve_scratch(&mut self.b_pack, b_len)?;
        Ok(())
    }
}

fn try_reserve_scratch(buffer: &mut Vec<f32>, required: usize) -> Result<(), KernelError> {
    if let Some(additional) = required.checked_sub(buffer.len())
        && additional > 0
    {
        #[cfg(test)]
        consume_injected_reservation_failure()?;
        buffer
            .try_reserve_exact(additional)
            .map_err(|_| KernelError::Allocation)?;
        buffer.resize(required, 0.0);
    }
    Ok(())
}

thread_local! {
    static PANEL_SCRATCH: RefCell<PanelScratch> = RefCell::new(PanelScratch::default());
}

#[cfg(test)]
thread_local! {
    static INJECTED_RESERVATION_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn consume_injected_reservation_failure() -> Result<(), KernelError> {
    INJECTED_RESERVATION_FAILURE.with(|slot| match slot.get() {
        Some(0) => {
            slot.set(None);
            Err(KernelError::Allocation)
        }
        Some(remaining) => {
            slot.set(Some(remaining - 1));
            Ok(())
        }
        None => Ok(()),
    })
}

#[cfg(test)]
pub(super) fn try_prepare_scratch_pair(a_len: usize, b_len: usize) -> Result<(), KernelError> {
    PanelScratch::default().prepare(a_len, b_len)
}

#[cfg(test)]
pub(super) fn with_injected_scratch_failure<Output>(
    fail_after_growths: usize,
    body: impl FnOnce() -> Output,
) -> Output {
    struct ScratchFailureGuard {
        previous_scratch: PanelScratch,
        previous_injection: Option<usize>,
    }
    impl Drop for ScratchFailureGuard {
        fn drop(&mut self) {
            let restored = std::mem::take(&mut self.previous_scratch);
            PANEL_SCRATCH.with(|cell| {
                *cell.borrow_mut() = restored;
            });
            INJECTED_RESERVATION_FAILURE.with(|slot| slot.set(self.previous_injection));
        }
    }
    let previous_scratch = PANEL_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    let previous_injection =
        INJECTED_RESERVATION_FAILURE.with(|slot| slot.replace(Some(fail_after_growths)));
    let _guard = ScratchFailureGuard {
        previous_scratch,
        previous_injection,
    };
    body()
}

/// Evaluates an arbitrary `MatrixOperand` tile using L2-blocked FP32 micro-panels in ascending K.
#[inline(always)]
pub(super) fn evaluate_blocked<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    left: MatrixOperand<'_>,
    right: MatrixOperand<'_>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) -> Result<(), KernelError> {
    evaluate_blocked_source::<MR, LANES, Vector>(
        vector,
        left,
        RightSource::Operand(right),
        bias,
        first_row,
        output,
    )
}

/// Evaluates a pre-packed BF16 weight slice: streams `M == 1` directly and L2-blocks `M > 1`.
#[inline(always)]
pub(super) fn evaluate_packed_bf16<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    left: MatrixOperand<'_>,
    right: PackedBFloat16Slice<'_>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) -> Result<(), KernelError> {
    let rows = output.row_count(right.columns());
    if rows == 1 {
        return evaluate_single_row_packed::<LANES, Vector>(
            vector, left, right, bias, first_row, output,
        );
    }
    evaluate_blocked_source::<MR, LANES, Vector>(
        vector,
        left,
        RightSource::Packed(right),
        bias,
        first_row,
        output,
    )
}

#[inline(always)]
fn evaluate_single_row_packed<const LANES: usize, Vector: Simd>(
    vector: Vector,
    left: MatrixOperand<'_>,
    right: PackedBFloat16Slice<'_>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) -> Result<(), KernelError> {
    let nr = 2 * LANES;
    let k_len = right.rows();
    let out_cols = right.columns();
    PANEL_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(k_len, 0)?;
        let a_row = &mut scratch.a_pack[..k_len];
        load_single_row(left, first_row, a_row);
        let dst_row = output.row_mut(0, out_cols);
        for block in 0..right.block_count() {
            let col_offset = block * nr;
            let active = (out_cols - col_offset).min(nr);
            let (acc0, acc1) =
                stream_packed_strip::<LANES, Vector>(vector, a_row, right.block(block));
            let (v0, v1) =
                add_optional_bias::<LANES, Vector>(vector, acc0, acc1, bias, col_offset, active);
            let first_half = active.min(LANES);
            let second_half = active.saturating_sub(LANES);
            store_pair_into::<LANES, Vector>(
                vector,
                v0,
                v1,
                first_half,
                second_half,
                &mut dst_row[col_offset..col_offset + active],
            );
        }
        Ok(())
    })
}

#[inline(always)]
fn stream_packed_strip<const LANES: usize, Vector: Simd>(
    vector: Vector,
    a_row: &[f32],
    panel_block: &[BFloat16],
) -> (Vector::f32s, Vector::f32s) {
    let mut acc0 = vector.splat_f32s(0.0);
    let mut acc1 = vector.splat_f32s(0.0);
    let mut b_buf = [0.0_f32; 32];
    let b_strip = &mut b_buf[..2 * LANES];
    for (&a_val, bf16_k) in a_row.iter().zip(panel_block.chunks_exact(2 * LANES)) {
        for (dst, src) in b_strip.iter_mut().zip(bf16_k) {
            *dst = src.to_binary32();
        }
        let (b_vecs, _) = Vector::as_simd_f32s(b_strip);
        let a = vector.splat_f32s(a_val);
        acc0 = fma_f32s(vector, a, b_vecs[0], acc0);
        acc1 = fma_f32s(vector, a, b_vecs[1], acc1);
    }
    (acc0, acc1)
}

#[inline(always)]
fn add_optional_bias<const LANES: usize, Vector: Simd>(
    vector: Vector,
    acc0: Vector::f32s,
    acc1: Vector::f32s,
    bias: Option<&[f32]>,
    col_offset: usize,
    active: usize,
) -> (Vector::f32s, Vector::f32s) {
    let Some(values) = bias else {
        return (acc0, acc1);
    };
    let slice = &values[col_offset..col_offset + active];
    let first_half = active.min(LANES);
    let second_half = active.saturating_sub(LANES);
    let b0 = vector.partial_load_f32s(&slice[..first_half]);
    let b1 = if second_half > 0 {
        vector.partial_load_f32s(&slice[LANES..LANES + second_half])
    } else {
        vector.splat_f32s(0.0)
    };
    (vector.add_f32s(acc0, b0), vector.add_f32s(acc1, b1))
}

#[inline(always)]
fn evaluate_blocked_source<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    left: MatrixOperand<'_>,
    right: RightSource<'_>,
    bias: Option<&[f32]>,
    first_row: usize,
    output: &mut OutputTileBuffer<'_, f32>,
) -> Result<(), KernelError> {
    let nr = 2 * LANES;
    let out_cols = right.columns();
    let tile_rows = output.row_count(out_cols);
    let k_total = operand_columns(left);
    PANEL_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(MC * KC, KC * NC)?;
        let PanelScratch { a_pack, b_pack } = &mut *scratch;
        for nc0 in (0..out_cols).step_by(NC) {
            let nc = (out_cols - nc0).min(NC);
            let n_blocks = nc.div_ceil(nr);
            for kc0 in (0..k_total).step_by(KC) {
                let kc = (k_total - kc0).min(KC);
                let b_used = &mut b_pack[..n_blocks * kc * nr];
                pack_b_panel::<LANES>(&right, kc0, kc, nc0, nc, b_used);
                let step_bias = if kc0 + kc == k_total { bias } else { None };
                run_mc_blocks::<MR, LANES, Vector>(
                    vector,
                    left,
                    b_used,
                    a_pack,
                    McBlockArgs {
                        first_row,
                        tile_rows,
                        out_cols,
                        nc0,
                        nc,
                        kc0,
                        kc,
                        first_k: kc0 == 0,
                        bias: step_bias,
                    },
                    output,
                );
            }
        }
        Ok(())
    })
}

struct McBlockArgs<'bias> {
    first_row: usize,
    tile_rows: usize,
    out_cols: usize,
    nc0: usize,
    nc: usize,
    kc0: usize,
    kc: usize,
    first_k: bool,
    bias: Option<&'bias [f32]>,
}

#[inline(always)]
fn run_mc_blocks<const MR: usize, const LANES: usize, Vector: Simd>(
    vector: Vector,
    left: MatrixOperand<'_>,
    b_panel: &[f32],
    a_pack: &mut [f32],
    args: McBlockArgs<'_>,
    output: &mut OutputTileBuffer<'_, f32>,
) {
    let nr = 2 * LANES;
    let n_blocks = args.nc.div_ceil(nr);
    for mc0 in (0..args.tile_rows).step_by(MC) {
        let mc = (args.tile_rows - mc0).min(MC);
        let m_blocks = mc.div_ceil(MR);
        let a_used = &mut a_pack[..m_blocks * args.kc * MR];
        pack_a_panel::<MR>(left, args.first_row + mc0, mc, args.kc0, args.kc, a_used);
        for nb in 0..n_blocks {
            let col_offset = args.nc0 + nb * nr;
            let active_cols = (args.nc - nb * nr).min(nr);
            let b_micro = &b_panel[nb * args.kc * nr..(nb + 1) * args.kc * nr];
            for mb in 0..m_blocks {
                let row_offset = mc0 + mb * MR;
                let active_rows = (mc - mb * MR).min(MR);
                let a_micro = &a_used[mb * args.kc * MR..(mb + 1) * args.kc * MR];
                let mut target = MicroTileTarget {
                    output,
                    output_columns: args.out_cols,
                    row_offset,
                    col_offset,
                    active_rows,
                    active_cols,
                    first_k: args.first_k,
                    bias: args.bias,
                };
                run_microkernel::<MR, LANES, Vector>(vector, a_micro, b_micro, &mut target);
            }
        }
    }
}
