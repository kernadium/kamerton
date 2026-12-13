"""Project-owned Triton IR for stable softmax cross entropy."""

import triton
import triton.language as tl

from .._common_triton import _clear_flag_kernel, _invalid_for_destination

__all__ = [
    "_clear_flag_kernel",
    "_softmax_cross_entropy_backward_kernel",
    "_softmax_cross_entropy_forward_row_kernel",
    "_softmax_cross_entropy_loss_finalize_kernel",
    "_validate_class_index_kernel",
]


@triton.jit(do_not_specialize=["output_width"])
def _validate_class_index_kernel(
    class_index_pointer,
    class_index_flag_pointer,
    output_width,
    class_index_storage_offset,
    class_index_stride,
):
    """Validate one exact uint32 target per row before numerical execution."""

    row = tl.program_id(0).to(tl.int64)
    selected_class = tl.load(
        class_index_pointer + class_index_storage_offset + row * class_index_stride
    ).to(tl.int64)
    if selected_class >= output_width:
        tl.atomic_or(class_index_flag_pointer, 1)


@triton.jit
def _accurate_exp_nonpositive(shifted):
    """Evaluate pure binary32 exp(shifted) for shifted <= 0 within <= 1 ULP across [-104, 0].

    AMDGPU lowers tl.exp(x) to llvm.exp2.f32(x * log2e), which amplifies rounding in the
    product x * log2e by ln(2) * |x| (~5.5 ULP per term around x = -20). Cody-Waite range
    reduction with exact 15-bit LN2_HI (0x3F317200) keeps k * LN2_HI exact for |k| <= 512,
    followed by a degree-7 Horner polynomial on |r| <= ln(2)/2 and split-exponent 2^k scaling
    covering both normal and subnormal binary32 outputs without branches.
    """

    # exp(-104.0) < 0.5 * 2^-149 (half the smallest binary32 subnormal), so exact IEEE result is 0.
    underflow_threshold = -104.0
    safe_shifted = tl.where((shifted >= underflow_threshold) & (shifted <= 0.0), shifted, 0.0)
    scale_exp_float = tl.floor(safe_shifted * 1.4426950408889634 + 0.5)
    scale_exp = tl.minimum(tl.maximum(scale_exp_float.to(tl.int32), -150), 0)
    scale_exp_f32 = scale_exp.to(tl.float32)
    reduced = (shifted - scale_exp_f32 * 0.693145751953125) - scale_exp_f32 * 1.428606765330187e-6
    poly = 1.984126984126984e-4
    poly = poly * reduced + 1.388888888888889e-3
    poly = poly * reduced + 8.333333333333333e-3
    poly = poly * reduced + 4.1666666666666664e-2
    poly = poly * reduced + 1.6666666666666666e-1
    poly = poly * reduced + 0.5
    poly = poly * reduced + 1.0
    poly = poly * reduced + 1.0
    half_exp = scale_exp >> 1
    rem_exp = scale_exp - half_exp
    scale_lo = ((half_exp + 127) << 23).to(tl.float32, bitcast=True)
    scale_hi = ((rem_exp + 127) << 23).to(tl.float32, bitcast=True)
    scaled = (poly * scale_lo) * scale_hi
    return tl.where(shifted < underflow_threshold, 0.0, scaled)


@triton.jit
def _compensated_log1p(non_maximum_sum, denominator):
    """Evaluate pure binary32 log(1 + non_maximum_sum) without small-sum cancellation."""

    # For u >= 1.0, log(1 + u) has no cancellation. For 0 <= u < 1.0 with fl(1 + u) == 1.0,
    # log(1 + u) == u to <= 0.5 ULP. Otherwise Sterbenz's lemma makes (denominator - 1.0) exact,
    # so log(denominator) * (u / (denominator - 1.0)) compensates the rounding in 1.0 + u.
    compensated_delta = tl.where(denominator == 1.0, 1.0, denominator - 1.0)
    compensated_log = tl.log(denominator) * (non_maximum_sum / compensated_delta)
    small_log = tl.where(denominator == 1.0, non_maximum_sum, compensated_log)
    return tl.where(non_maximum_sum >= 1.0, tl.log(denominator), small_log)


@triton.jit(do_not_specialize=["output_width"])
def _softmax_cross_entropy_forward_row_kernel(
    logits_pointer,
    class_index_pointer,
    probability_pointer,
    row_loss_pointer,
    nonfinite_flag_pointer,
    output_width,
    destination_is_bfloat16: tl.constexpr,
    logits_storage_offset,
    logits_row_stride,
    logits_column_stride,
    class_index_storage_offset,
    class_index_stride,
    retain_probability: tl.constexpr,
):
    """Evaluate one stable row in ascending column order and store its outputs."""

    # GRAPH-001 stable softmax cross entropy, per row with maximum m at first argmax k and class y:
    # Separating column k changes the denominator summation order from sum_j exp(logits_j - m) to
    # 1.0 + sum_{j != k} exp(logits_j - m) so compensated pure binary32 log1p(non_maximum_sum)
    # avoids near-zero log(1 + s) cancellation while tied maxima still contribute 1.0 to the sum.
    row = tl.program_id(0).to(tl.int64)
    row_origin = logits_pointer + logits_storage_offset + row * logits_row_stride
    row_maximum = tl.load(row_origin).to(tl.float32)
    max_column = tl.zeros((), dtype=tl.int64)
    nonfinite = _invalid_for_destination(row_maximum, False)
    for column in tl.range(1, output_width):
        logit = tl.load(row_origin + column * logits_column_stride).to(tl.float32)
        nonfinite |= _invalid_for_destination(logit, False)
        is_greater = logit > row_maximum
        row_maximum = tl.where(is_greater, logit, row_maximum)
        max_column = tl.where(is_greater, tl.zeros((), dtype=tl.int64) + column, max_column)

    non_maximum_sum = tl.zeros((), dtype=tl.float32)
    for column in tl.range(0, output_width):
        logit = tl.load(row_origin + column * logits_column_stride).to(tl.float32)
        shifted = logit - row_maximum
        exponential = _accurate_exp_nonpositive(shifted)
        is_first_maximum = (tl.zeros((), dtype=tl.int64) + column) == max_column
        non_maximum_sum += tl.where(is_first_maximum, 0.0, exponential)
        nonfinite |= (
            _invalid_for_destination(shifted, False)
            | _invalid_for_destination(exponential, False)
            | _invalid_for_destination(non_maximum_sum, False)
        )
    denominator = 1.0 + non_maximum_sum
    nonfinite |= _invalid_for_destination(denominator, False) | (denominator <= 0.0)

    for column in tl.range(0, output_width):
        logit = tl.load(row_origin + column * logits_column_stride).to(tl.float32)
        shifted = logit - row_maximum
        exponential = _accurate_exp_nonpositive(shifted)
        probability = exponential / denominator
        if retain_probability:
            tl.store(probability_pointer + row * output_width + column, probability)
        nonfinite |= (
            _invalid_for_destination(shifted, False)
            | _invalid_for_destination(exponential, False)
            | _invalid_for_destination(probability, destination_is_bfloat16)
        )

    selected_class = tl.load(
        class_index_pointer + class_index_storage_offset + row * class_index_stride
    ).to(tl.int64)
    selected_logit = tl.load(row_origin + selected_class * logits_column_stride).to(tl.float32)
    log_denominator = _compensated_log1p(non_maximum_sum, denominator)
    target_difference = row_maximum - selected_logit
    row_loss = log_denominator + target_difference
    tl.store(row_loss_pointer + row, row_loss)
    nonfinite |= (
        _invalid_for_destination(selected_logit, False)
        | _invalid_for_destination(log_denominator, False)
        | _invalid_for_destination(target_difference, False)
        | _invalid_for_destination(row_loss, False)
    )
    if nonfinite:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["batch_size"])
def _softmax_cross_entropy_loss_finalize_kernel(
    row_loss_pointer,
    loss_pointer,
    nonfinite_flag_pointer,
    batch_size,
):
    """Reduce row losses in ascending batch order and store one fp32 mean."""

    loss_sum = tl.zeros((), dtype=tl.float32)
    nonfinite = tl.zeros((), dtype=tl.int32)
    for row in tl.range(0, batch_size):
        row_loss = tl.load(row_loss_pointer + row).to(tl.float32)
        loss_sum += row_loss
        nonfinite |= _invalid_for_destination(row_loss, False).to(tl.int32)
        nonfinite |= _invalid_for_destination(loss_sum, False).to(tl.int32)
    loss = loss_sum / batch_size
    tl.store(loss_pointer, loss)
    nonfinite |= _invalid_for_destination(loss, False).to(tl.int32)
    if nonfinite != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["batch_size", "output_width"])
def _softmax_cross_entropy_backward_kernel(
    probability_pointer,
    class_index_pointer,
    loss_gradient_pointer,
    logits_gradient_pointer,
    nonfinite_flag_pointer,
    batch_size,
    output_width,
    destination_is_bfloat16: tl.constexpr,
    probability_storage_offset,
    probability_row_stride,
    probability_column_stride,
    class_index_storage_offset,
    class_index_stride,
    loss_gradient_storage_offset,
):
    """Apply one-hot subtraction, batch mean, upstream scale, and declared store."""

    logical_index = tl.program_id(0).to(tl.int64)
    row = logical_index // output_width
    column = logical_index % output_width
    probability = tl.load(
        probability_pointer
        + probability_storage_offset
        + row * probability_row_stride
        + column * probability_column_stride
    ).to(tl.float32)
    selected_class = tl.load(
        class_index_pointer + class_index_storage_offset + row * class_index_stride
    ).to(tl.int64)
    loss_gradient = tl.load(loss_gradient_pointer + loss_gradient_storage_offset).to(tl.float32)
    one_hot = tl.where(column == selected_class, 1.0, 0.0)
    difference = probability - one_hot
    mean_gradient = difference / batch_size
    logits_gradient = mean_gradient * loss_gradient
    tl.store(logits_gradient_pointer + logical_index, logits_gradient)
    nonfinite = (
        _invalid_for_destination(probability, False)
        | _invalid_for_destination(loss_gradient, False)
        | _invalid_for_destination(difference, False)
        | _invalid_for_destination(mean_gradient, False)
        | _invalid_for_destination(logits_gradient, destination_is_bfloat16)
    )
    if nonfinite:
        tl.atomic_or(nonfinite_flag_pointer, 1)
