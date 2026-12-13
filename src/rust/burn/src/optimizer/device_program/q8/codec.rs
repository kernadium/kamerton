//! Padded blockwise Q8 decode and encode tensor primitives over uniform `[blocks, 256]` blocks.

use burn::tensor::{Bool, FloatDType, Int, IntDType, Tensor};

use super::super::{canonical_nonnegative, positive_zero};
use super::{DecodedQ8Blocks, EncodedQ8Blocks};

pub(in super::super) const Q8_BLOCK_SIZE: usize = 256;
// Caps the `[chunk, 256]` f64 distance table at 32 MiB while running all calibration tensors in one
// `argmin(1)` pass without `Tensor::cat`, `Select` unrolling, or mixed `U8`/`F64` fusion widths.
const QUANTIZE_CHUNK_ELEMENTS: usize = 16_384;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum Q8SignKind {
    Signed,
    Unsigned,
}

impl Q8SignKind {
    const fn zero_code(self) -> u8 {
        match self {
            Self::Signed => 127_u8,
            Self::Unsigned => 0_u8,
        }
    }
}

struct NormalizedBlocks {
    blocks: usize,
    padded_length: usize,
    scales: Tensor<1>,
    scale_is_zero: Tensor<1, Bool>,
    normalized_padded: Tensor<1>,
}

pub(in super::super) fn pad_to_blocks_u8(
    flat: Tensor<1, Int>,
    element_count: usize,
    fill_code: u8,
) -> (Tensor<2, Int>, usize) {
    let blocks = element_count.div_ceil(Q8_BLOCK_SIZE);
    let padded_length = blocks * Q8_BLOCK_SIZE;
    if padded_length == element_count {
        return (flat.reshape([blocks, Q8_BLOCK_SIZE]), blocks);
    }
    let zero_seed = flat.clone().slice(0..1).zeros_like();
    let fill_seed = if fill_code == 0 {
        zero_seed
    } else {
        zero_seed.add_scalar(fill_code)
    };
    let padded = fill_seed
        .repeat_dim(0, padded_length)
        .slice_assign(0..element_count, flat);
    (padded.reshape([blocks, Q8_BLOCK_SIZE]), blocks)
}

pub(in super::super) fn unpad_flat_u8(
    padded: Tensor<1, Int>,
    element_count: usize,
    padded_length: usize,
) -> Tensor<1, Int> {
    if padded_length == element_count {
        padded
    } else {
        padded.slice(0..element_count)
    }
}

fn pad_to_blocks_f32(flat: Tensor<1>, element_count: usize) -> (Tensor<2>, usize) {
    let blocks = element_count.div_ceil(Q8_BLOCK_SIZE);
    let padded_length = blocks * Q8_BLOCK_SIZE;
    if padded_length == element_count {
        return (flat.reshape([blocks, Q8_BLOCK_SIZE]), blocks);
    }
    let padded = flat
        .clone()
        .slice(0..1)
        .zeros_like()
        .repeat_dim(0, padded_length)
        .slice_assign(0..element_count, flat);
    (padded.reshape([blocks, Q8_BLOCK_SIZE]), blocks)
}

fn unpad_flat_f32(padded: Tensor<1>, element_count: usize, padded_length: usize) -> Tensor<1> {
    if padded_length == element_count {
        padded
    } else {
        padded.slice(0..element_count)
    }
}

pub(in super::super) fn decode_blocks(
    destination: Tensor<2>,
    codes: Tensor<2, Int>,
    scales: Tensor<1>,
    codebook: Tensor<1>,
    sign_kind: Q8SignKind,
    element_count: usize,
) -> DecodedQ8Blocks {
    let shape = destination.dims();
    let flat_codes = codes.reshape([element_count]);
    let scales_finite = scales.clone().is_finite();
    let finite = codebook
        .clone()
        .is_finite()
        .all()
        .bool_and(scales_finite.clone().all());
    // Padding partial tails with `zero_code` is neutral for both endpoint (`0`/`255`) and
    // `canonical_zero` (`all == zero_code`) checks, and tail outputs are sliced off below.
    let (codes_matrix, blocks) = pad_to_blocks_u8(flat_codes, element_count, sign_kind.zero_code());
    let padded_length = blocks * Q8_BLOCK_SIZE;
    let canonical =
        decode_canonical_blocks(&codes_matrix, &scales, scales_finite, sign_kind, blocks);
    let status = finite.clone().bool_and(canonical);
    // Cast U8 codes to I32 before `select` so fusion vectorizes the gather at width 4 (`float_4`)
    // instead of width 16 (`float_16`), avoiding chained 16-deep aggregate initializers in HIP RTC.
    let flat_indices = codes_matrix.reshape([padded_length]).cast(IntDType::I32);
    let scaled = codebook
        .select(0, flat_indices)
        .reshape([blocks, Q8_BLOCK_SIZE])
        .mul(scales.reshape([blocks, 1]))
        .reshape([padded_length]);
    let decoded_flat = unpad_flat_f32(scaled, element_count, padded_length);
    DecodedQ8Blocks {
        values: decoded_flat.reshape(shape),
        status,
        finite,
    }
}

fn decode_canonical_blocks(
    codes_matrix: &Tensor<2, Int>,
    scales: &Tensor<1>,
    scales_finite: Tensor<1, Bool>,
    sign_kind: Q8SignKind,
    blocks: usize,
) -> Tensor<1, Bool> {
    let endpoint = match sign_kind {
        Q8SignKind::Signed => codes_matrix
            .clone()
            .equal_elem(0_u8)
            .bool_or(codes_matrix.clone().equal_elem(u8::MAX))
            .any_dim(1),
        Q8SignKind::Unsigned => codes_matrix.clone().equal_elem(u8::MAX).any_dim(1),
    }
    .reshape([blocks]);
    let canonical_zero = codes_matrix
        .clone()
        .equal_elem(sign_kind.zero_code())
        .all_dim(1)
        .reshape([blocks]);
    let scale_zero = positive_zero(scales.clone());
    let positive_scale = scales.clone().greater_elem(0.0).bool_and(scales_finite);
    scale_zero
        .bool_and(canonical_zero)
        .bool_or(positive_scale.bool_and(endpoint))
        .all()
}

pub(in super::super) fn encode_blocks(
    values: Tensor<2>,
    codebook: Tensor<1>,
    sign_kind: Q8SignKind,
    element_count: usize,
) -> EncodedQ8Blocks {
    // Each tensor-local row-major block stores max magnitude as fp32 scale and the nearest
    // protected-codebook value after fp32 normalization; ties select the lower code. Both signed
    // zeros use the sole canonical code 127 (OPT-STATE-001).
    let shape = values.dims();
    let flat_values = values.reshape([element_count]);
    let normalized = normalize_padded_blocks(&flat_values, element_count, sign_kind);
    let finite = codebook
        .clone()
        .is_finite()
        .all()
        .bool_and(flat_values.clone().is_finite().all())
        .bool_and(normalized.scales.clone().is_finite().all());
    let domain_valid = match sign_kind {
        Q8SignKind::Signed => canonical_nonnegative(normalized.scales.clone()).all(),
        Q8SignKind::Unsigned => flat_values.greater_equal_elem(0.0).all(),
    };
    let status = finite.clone().bool_and(domain_valid);
    let zero_mask = normalized
        .scale_is_zero
        .reshape([normalized.blocks, 1])
        .expand([normalized.blocks, Q8_BLOCK_SIZE]);
    let padded_codes = quantize_normalized_values(
        normalized.normalized_padded,
        codebook,
        normalized.padded_length,
    )
    .reshape([normalized.blocks, Q8_BLOCK_SIZE])
    .mask_fill(zero_mask, sign_kind.zero_code())
    .reshape([normalized.padded_length]);
    let flat_codes = unpad_flat_u8(padded_codes, element_count, normalized.padded_length);
    EncodedQ8Blocks {
        codes: flat_codes.reshape(shape),
        scales: normalized.scales,
        status,
        finite,
    }
}

fn normalize_padded_blocks(
    flat_values: &Tensor<1>,
    element_count: usize,
    sign_kind: Q8SignKind,
) -> NormalizedBlocks {
    let (values_matrix, blocks) = pad_to_blocks_f32(flat_values.clone(), element_count);
    let padded_length = blocks * Q8_BLOCK_SIZE;
    // Collapse `[blocks, 1]` to 1D `[blocks]` before computing scale masks so fusion never emits
    // broadcasted `[blocks, 1]` outputs on the 2D `[blocks, 256]` grid.
    let raw_scales = match sign_kind {
        Q8SignKind::Signed => values_matrix.clone().abs().max_dim(1),
        Q8SignKind::Unsigned => values_matrix.clone().max_dim(1),
    }
    .reshape([blocks]);
    let scales = raw_scales
        .clone()
        .mask_fill(raw_scales.equal_elem(0.0), 0.0);
    let scale_is_zero = scales.clone().equal_elem(0.0);
    let normalization_scale = scales.clone().mask_fill(scale_is_zero.clone(), 1.0);
    let normalized_padded = values_matrix
        .div(normalization_scale.reshape([blocks, 1]))
        .reshape([padded_length]);
    NormalizedBlocks {
        blocks,
        padded_length,
        scales,
        scale_is_zero,
        normalized_padded,
    }
}

fn quantize_normalized_values(
    normalized_padded: Tensor<1>,
    codebook: Tensor<1>,
    padded_length: usize,
) -> Tensor<1, Int> {
    let codebook_f64 = codebook.cast(FloatDType::F64).unsqueeze_dim::<2>(0);
    if padded_length <= QUANTIZE_CHUNK_ELEMENTS {
        return quantize_chunk_f64(normalized_padded, codebook_f64, padded_length);
    }
    let first_chunk = quantize_chunk_f64(
        normalized_padded.clone().slice(0..QUANTIZE_CHUNK_ELEMENTS),
        codebook_f64.clone(),
        QUANTIZE_CHUNK_ELEMENTS,
    );
    let mut flat_codes = first_chunk
        .clone()
        .slice(0..1)
        .zeros_like()
        .repeat_dim(0, padded_length)
        .slice_assign(0..QUANTIZE_CHUNK_ELEMENTS, first_chunk);
    let mut start = QUANTIZE_CHUNK_ELEMENTS;
    while start < padded_length {
        let end = (start + QUANTIZE_CHUNK_ELEMENTS).min(padded_length);
        let chunk_codes = quantize_chunk_f64(
            normalized_padded.clone().slice(start..end),
            codebook_f64.clone(),
            end - start,
        );
        flat_codes = flat_codes.slice_assign(start..end, chunk_codes);
        start = end;
    }
    flat_codes
}

fn quantize_chunk_f64(chunk: Tensor<1>, codebook_f64: Tensor<2>, length: usize) -> Tensor<1, Int> {
    // `argmin(1)` in fp64 guarantees lowest-index tie-breaking (OPT-STATE-001).
    chunk
        .cast(FloatDType::F64)
        .unsqueeze_dim::<2>(1)
        .sub(codebook_f64)
        .abs()
        .argmin(1)
        .reshape([length])
        .cast(IntDType::U8)
}
