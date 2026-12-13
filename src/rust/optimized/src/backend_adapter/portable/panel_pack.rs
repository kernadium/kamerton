//! Panel packing helpers widening row-major, column-major, and pre-packed BF16 strips to FP32.

use crate::kernels::{MatrixElement, MatrixOperand, MatrixView, PackedBFloat16Slice};

/// Right-hand operand source for L2-blocked FP32 panel packing.
pub(super) enum RightSource<'values> {
    Operand(MatrixOperand<'values>),
    Packed(PackedBFloat16Slice<'values>),
}

impl RightSource<'_> {
    pub(super) const fn columns(&self) -> usize {
        match self {
            Self::Operand(MatrixOperand::Binary32(view)) => view.columns(),
            Self::Operand(MatrixOperand::BFloat16(view)) => view.columns(),
            Self::Packed(slice) => slice.columns(),
        }
    }
}

pub(super) const fn operand_columns(operand: MatrixOperand<'_>) -> usize {
    match operand {
        MatrixOperand::Binary32(view) => view.columns(),
        MatrixOperand::BFloat16(view) => view.columns(),
    }
}

pub(super) fn load_single_row(operand: MatrixOperand<'_>, row: usize, dst: &mut [f32]) {
    match operand {
        MatrixOperand::Binary32(view) => load_single_row_view(view, row, dst),
        MatrixOperand::BFloat16(view) => load_single_row_view(view, row, dst),
    }
}

fn load_single_row_view<Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    row: usize,
    dst: &mut [f32],
) {
    if let Some(src) = view.contiguous_row(row, 0, dst.len()) {
        for (out, &value) in dst.iter_mut().zip(src) {
            *out = value.binary32();
        }
    } else {
        for (col, out) in dst.iter_mut().enumerate() {
            *out = view.load(row, col);
        }
    }
}

pub(super) fn pack_a_panel<const MR: usize>(
    operand: MatrixOperand<'_>,
    row_start: usize,
    mc: usize,
    kc0: usize,
    kc: usize,
    dst: &mut [f32],
) {
    match operand {
        MatrixOperand::Binary32(view) => pack_a_view::<MR, _>(view, row_start, mc, kc0, kc, dst),
        MatrixOperand::BFloat16(view) => pack_a_view::<MR, _>(view, row_start, mc, kc0, kc, dst),
    }
}

fn pack_a_view<const MR: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    row_start: usize,
    mc: usize,
    kc0: usize,
    kc: usize,
    dst: &mut [f32],
) {
    let transposed = view.transpose();
    let col_major = view.is_col_major();
    for (mb, micro) in dst.chunks_exact_mut(kc * MR).enumerate() {
        let base_row = row_start + mb * MR;
        let active_rows = (mc - mb * MR).min(MR);
        if active_rows < MR {
            micro.fill(0.0);
        }
        if col_major {
            pack_a_col_major::<MR, _>(view, transposed, base_row, active_rows, kc0, kc, micro);
        } else {
            pack_a_row_major::<MR, _>(view, base_row, active_rows, kc0, kc, micro);
        }
    }
}

fn pack_a_col_major<const MR: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    transposed: MatrixView<'_, Element>,
    base_row: usize,
    active_rows: usize,
    kc0: usize,
    kc: usize,
    micro: &mut [f32],
) {
    for k in 0..kc {
        let out = &mut micro[k * MR..k * MR + active_rows];
        if let Some(col_slice) = transposed.contiguous_row(kc0 + k, base_row, active_rows) {
            for (slot, &value) in out.iter_mut().zip(col_slice) {
                *slot = value.binary32();
            }
        } else {
            for (r, slot) in out.iter_mut().enumerate() {
                *slot = view.load(base_row + r, kc0 + k);
            }
        }
    }
}

fn pack_a_row_major<const MR: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    base_row: usize,
    active_rows: usize,
    kc0: usize,
    kc: usize,
    micro: &mut [f32],
) {
    let mut rows = [&[][..]; MR];
    let all_contiguous = rows[..active_rows].iter_mut().enumerate().all(|(r, slot)| {
        let Some(slice) = view.contiguous_row(base_row + r, kc0, kc) else {
            return false;
        };
        *slot = slice;
        true
    });
    if all_contiguous {
        for k in 0..kc {
            let out = &mut micro[k * MR..k * MR + MR];
            for r in 0..active_rows {
                out[r] = rows[r][k].binary32();
            }
        }
    } else {
        for k in 0..kc {
            let out = &mut micro[k * MR..k * MR + MR];
            for (r, slot) in out.iter_mut().enumerate().take(active_rows) {
                *slot = view.load(base_row + r, kc0 + k);
            }
        }
    }
}

pub(super) fn pack_b_panel<const LANES: usize>(
    source: &RightSource<'_>,
    kc0: usize,
    kc: usize,
    nc0: usize,
    nc: usize,
    dst: &mut [f32],
) {
    match source {
        RightSource::Packed(slice) => {
            let nr = 2 * LANES;
            let first_block = nc0 / nr;
            for (nb, micro) in dst.chunks_exact_mut(kc * nr).enumerate() {
                let block = slice.block(first_block + nb);
                let src = &block[kc0 * nr..(kc0 + kc) * nr];
                for (out, &value) in micro.iter_mut().zip(src) {
                    *out = value.to_binary32();
                }
            }
        }
        RightSource::Operand(MatrixOperand::Binary32(view)) => {
            pack_b_view::<LANES, _>(*view, kc0, kc, nc0, nc, dst);
        }
        RightSource::Operand(MatrixOperand::BFloat16(view)) => {
            pack_b_view::<LANES, _>(*view, kc0, kc, nc0, nc, dst);
        }
    }
}

fn pack_b_view<const LANES: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    kc0: usize,
    kc: usize,
    nc0: usize,
    nc: usize,
    dst: &mut [f32],
) {
    let nr = 2 * LANES;
    let transposed = view.transpose();
    let col_major = view.is_col_major();
    for (nb, micro) in dst.chunks_exact_mut(kc * nr).enumerate() {
        let base_col = nc0 + nb * nr;
        let active_cols = (nc - nb * nr).min(nr);
        if active_cols < nr {
            micro.fill(0.0);
        }
        if col_major {
            pack_b_col_major::<LANES, _>(view, transposed, base_col, active_cols, kc0, kc, micro);
        } else {
            pack_b_row_major::<LANES, _>(view, base_col, active_cols, kc0, kc, micro);
        }
    }
}

fn pack_b_col_major<const LANES: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    transposed: MatrixView<'_, Element>,
    base_col: usize,
    active_cols: usize,
    kc0: usize,
    kc: usize,
    micro: &mut [f32],
) {
    let nr = 2 * LANES;
    for lane in 0..active_cols {
        if let Some(strip) = transposed.contiguous_row(base_col + lane, kc0, kc) {
            for (k, &value) in strip.iter().enumerate() {
                micro[k * nr + lane] = value.binary32();
            }
        } else {
            for k in 0..kc {
                micro[k * nr + lane] = view.load(kc0 + k, base_col + lane);
            }
        }
    }
}

fn pack_b_row_major<const LANES: usize, Element: MatrixElement>(
    view: MatrixView<'_, Element>,
    base_col: usize,
    active_cols: usize,
    kc0: usize,
    kc: usize,
    micro: &mut [f32],
) {
    let nr = 2 * LANES;
    for k in 0..kc {
        let out = &mut micro[k * nr..k * nr + active_cols];
        if let Some(strip) = view.contiguous_row(kc0 + k, base_col, active_cols) {
            for (slot, &value) in out.iter_mut().zip(strip) {
                *slot = value.binary32();
            }
        } else {
            for (lane, slot) in out.iter_mut().enumerate() {
                *slot = view.load(kc0 + k, base_col + lane);
            }
        }
    }
}
