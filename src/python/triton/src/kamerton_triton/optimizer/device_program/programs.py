"""Project-owned Triton programs for request-selected python_triton AdamW transitions."""

import triton
import triton.language as tl


@triton.jit
def _add_pair(left, right):
    """Add two partials: the combine of every python_triton sum reduction (tl.reduce, not tl.sum).

    tl.sum reduces with the same addition, but the pinned Triton builds an ast.AnnAssign without
    ``simple`` for its annotated ``dtype`` default, which CPython 3.14 deprecates; under -W error
    that warning fails the compile. Integer sums keep tl.sum's widening: booleans become uint32.
    """

    return left + right


@triton.jit
def _clear_status_kernel(status_pointer):
    tl.store(status_pointer, 0)


@triton.jit
def _invalid_binary32(value):
    maximum_binary32 = 3.4028234663852886e38
    return (value != value) | (tl.abs(value) > maximum_binary32)


@triton.jit
def _is_negative_zero(value):
    bits = value.to(tl.uint32, bitcast=True)
    return bits == 0x80000000


@triton.jit
def _invalid_beta_product(value, active):
    return (
        _invalid_binary32(value)
        | (value < 0.0)
        | (value > 1.0)
        | (active & (value == 1.0))
        | _is_negative_zero(value)
    )


@triton.jit
def _invalid_moment_pair(first, second):
    return _invalid_binary32(first) | _invalid_binary32(second) | (second < 0.0)


@triton.jit
def _codebook_value(code, codebook_pointer):
    """Load exact retained uint32 words, preserving the prior out-of-range zero."""

    bits = tl.load(codebook_pointer + code, mask=(code >= 0) & (code < 256), other=0)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _nearest_code(normalized, codebook_pointer):
    lower_bound = tl.zeros(normalized.shape, dtype=tl.int32)
    upper_bound = tl.full(normalized.shape, 255, tl.int32)
    for _search_round in tl.static_range(0, 8):
        middle = (lower_bound + upper_bound) // 2
        value = _codebook_value(middle, codebook_pointer)
        move_right = value < normalized
        lower_bound = tl.where(move_right, middle + 1, lower_bound)
        upper_bound = tl.where(move_right, upper_bound, middle)
    upper_code = lower_bound
    lower_code = tl.maximum(0, upper_code - 1)
    upper_value = _codebook_value(upper_code, codebook_pointer)
    lower_value = _codebook_value(lower_code, codebook_pointer)
    normalized_binary64 = normalized.to(tl.float64)
    lower_distance = tl.abs(normalized_binary64 - lower_value.to(tl.float64))
    upper_distance = tl.abs(upper_value.to(tl.float64) - normalized_binary64)
    nearest = tl.where(lower_distance <= upper_distance, lower_code, upper_code)
    return nearest.to(tl.uint8)


@triton.jit(do_not_specialize=["element_count"])
def _advance_cohort_products_kernel(
    first_product_pointer,
    second_product_pointer,
    next_first_product_pointer,
    next_second_product_pointer,
    status_pointer,
    beta_one_pointer,
    beta_two_pointer,
    element_count,
    cohort_activity_pointer,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    first = tl.load(first_product_pointer + offsets, mask=mask, other=1.0).to(tl.float32)
    second = tl.load(second_product_pointer + offsets, mask=mask, other=1.0).to(tl.float32)
    beta_one = tl.load(beta_one_pointer).to(tl.float32)
    beta_two = tl.load(beta_two_pointer).to(tl.float32)
    active = tl.load(cohort_activity_pointer + offsets, mask=mask, other=0) != 0
    next_first = tl.where(active, first * beta_one, first)
    next_second = tl.where(active, second * beta_two, second)
    tl.store(next_first_product_pointer + offsets, next_first, mask=mask)
    tl.store(next_second_product_pointer + offsets, next_second, mask=mask)
    invalid = (
        _invalid_binary32(first)
        | _invalid_binary32(second)
        | _invalid_binary32(next_first)
        | _invalid_binary32(next_second)
        | (first < 0.0)
        | (first > 1.0)
        | (second < 0.0)
        | (second > 1.0)
        | _is_negative_zero(first)
        | _is_negative_zero(second)
    ) & mask
    if tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0:
        tl.atomic_or(status_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _update_parameter_kernel(
    parameter_pointer,
    gradient_pointer,
    first_moment_pointer,
    second_moment_pointer,
    first_product_pointer,
    second_product_pointer,
    next_parameter_pointer,
    next_first_moment_pointer,
    next_second_moment_pointer,
    status_pointer,
    learning_rate_pointer,
    beta_one_pointer,
    beta_two_pointer,
    optimizer_epsilon_pointer,
    weight_decay_pointer,
    element_count,
    cohort_base,
    cohort_divisor,
    cohort_modulus,
    cohort_activity_pointer,
    cohort_by_modulus: tl.constexpr,
    apply_weight_decay: tl.constexpr,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    parameter = tl.load(parameter_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    gradient = tl.load(gradient_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    first = tl.load(first_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    second = tl.load(second_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    cohort_offset = offsets % cohort_modulus if cohort_by_modulus else offsets // cohort_divisor
    cohort = cohort_base + cohort_offset
    active = (tl.load(cohort_activity_pointer + cohort, mask=mask, other=0) != 0) & mask
    first_product = tl.load(first_product_pointer + cohort, mask=mask, other=1.0).to(tl.float32)
    second_product = tl.load(second_product_pointer + cohort, mask=mask, other=1.0).to(tl.float32)
    learning_rate = tl.load(learning_rate_pointer).to(tl.float32)
    beta_one = tl.load(beta_one_pointer).to(tl.float32)
    beta_two = tl.load(beta_two_pointer).to(tl.float32)
    optimizer_epsilon = tl.load(optimizer_epsilon_pointer).to(tl.float32)
    weight_decay = tl.load(weight_decay_pointer).to(tl.float32)
    active_gradient = tl.where(active, gradient, 0.0)
    updated_first = beta_one * tl.where(active, first, 0.0) + (1.0 - beta_one) * active_gradient
    gradient_square = active_gradient * active_gradient
    updated_second = beta_two * tl.where(active, second, 0.0) + (1.0 - beta_two) * gradient_square
    first_correction = tl.where(active, 1.0 - first_product, 1.0)
    second_correction = tl.where(active, 1.0 - second_product, 1.0)
    corrected_first = tl.div_rn(updated_first, first_correction)
    corrected_second = tl.div_rn(updated_second, second_correction)
    adaptive_direction = tl.div_rn(
        corrected_first,
        tl.sqrt_rn(corrected_second) + optimizer_epsilon,
    )
    decay_multiplier = 1.0 - learning_rate * weight_decay if apply_weight_decay else 1.0
    updated_parameter = tl.where(active, parameter, 0.0) * decay_multiplier
    updated_parameter = updated_parameter - learning_rate * adaptive_direction
    next_parameter = tl.where(active, updated_parameter, parameter)
    next_first = tl.where(active, updated_first, first)
    next_second = tl.where(active, updated_second, second)

    tl.store(next_parameter_pointer + offsets, next_parameter, mask=mask)
    tl.store(next_first_moment_pointer + offsets, next_first, mask=mask)
    tl.store(next_second_moment_pointer + offsets, next_second, mask=mask)
    invalid = (
        _invalid_binary32(parameter)
        | _invalid_binary32(gradient)
        | _invalid_moment_pair(first, second)
        | _invalid_beta_product(first_product, active)
        | _invalid_beta_product(second_product, active)
        | _invalid_moment_pair(next_first, next_second)
        | _invalid_binary32(gradient_square)
        | _invalid_binary32(corrected_first)
        | _invalid_binary32(corrected_second)
        | _invalid_binary32(adaptive_direction)
        | _invalid_binary32(next_parameter)
    ) & mask
    if tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0:
        tl.atomic_or(status_pointer, 1)


@triton.jit
def _decode_blockwise_moments_kernel(
    first_code_pointer,
    first_scale_pointer,
    second_code_pointer,
    second_scale_pointer,
    first_moment_pointer,
    second_moment_pointer,
    status_pointer,
    element_count,
    signed_codebook_pointer,
    unsigned_codebook_pointer,
    block_size: tl.constexpr,
):
    block_number = tl.program_id(0)
    offsets = block_number * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    first_code = tl.load(first_code_pointer + offsets, mask=mask, other=127).to(tl.int32)
    second_code = tl.load(second_code_pointer + offsets, mask=mask, other=0).to(tl.int32)
    first_scale = tl.load(first_scale_pointer + block_number).to(tl.float32)
    second_scale = tl.load(second_scale_pointer + block_number).to(tl.float32)
    first = first_scale * _codebook_value(first_code, signed_codebook_pointer)
    second = second_scale * _codebook_value(second_code, unsigned_codebook_pointer)
    tl.store(first_moment_pointer + offsets, first, mask=mask)
    tl.store(second_moment_pointer + offsets, second, mask=mask)
    first_endpoint = (
        tl.reduce((((first_code == 0) | (first_code == 255)) & mask).to(tl.uint32), 0, _add_pair)
        != 0
    )
    second_endpoint = tl.reduce(((second_code == 255) & mask).to(tl.uint32), 0, _add_pair) != 0
    invalid = (
        _invalid_binary32(first_scale)
        | _invalid_binary32(second_scale)
        | (first_scale < 0.0)
        | (second_scale < 0.0)
        | _is_negative_zero(first_scale)
        | _is_negative_zero(second_scale)
        | (
            (first_scale == 0.0)
            & (tl.reduce(((first_code != 127) & mask).to(tl.uint32), 0, _add_pair) != 0)
        )
        | (
            (second_scale == 0.0)
            & (tl.reduce(((second_code != 0) & mask).to(tl.uint32), 0, _add_pair) != 0)
        )
        | ((first_scale != 0.0) & ~first_endpoint)
        | ((second_scale != 0.0) & ~second_endpoint)
        | (
            tl.reduce(
                ((_invalid_binary32(first) | _invalid_binary32(second)) & mask).to(tl.uint32),
                0,
                _add_pair,
            )
            != 0
        )
    )
    if invalid:
        tl.atomic_or(status_pointer, 1)


@triton.jit
def _encode_active_blockwise_moments_kernel(
    first_moment_pointer,
    second_moment_pointer,
    old_first_code_pointer,
    old_first_scale_pointer,
    old_second_code_pointer,
    old_second_scale_pointer,
    first_code_pointer,
    first_scale_pointer,
    second_code_pointer,
    second_scale_pointer,
    status_pointer,
    element_count,
    cohort_activity_pointer,
    cohort_base,
    cohort_divisor,
    cohort_modulus,
    signed_codebook_pointer,
    unsigned_codebook_pointer,
    cohort_by_modulus: tl.constexpr,
    block_size: tl.constexpr,
):
    """Encode each intersecting block once; copy entirely frozen stored blocks exactly."""

    block_number = tl.program_id(0)
    offsets = block_number * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    cohort_offset = offsets % cohort_modulus if cohort_by_modulus else offsets // cohort_divisor
    activity = tl.load(cohort_activity_pointer + cohort_base + cohort_offset, mask=mask, other=0)
    if tl.reduce((activity != 0).to(tl.int32), 0, _add_pair) != 0:
        _encode_blockwise_moments_kernel(
            first_moment_pointer,
            second_moment_pointer,
            first_code_pointer,
            first_scale_pointer,
            second_code_pointer,
            second_scale_pointer,
            status_pointer,
            element_count,
            signed_codebook_pointer,
            unsigned_codebook_pointer,
            block_size,
        )
    else:
        first_code = tl.load(old_first_code_pointer + offsets, mask=mask, other=127)
        second_code = tl.load(old_second_code_pointer + offsets, mask=mask, other=0)
        first_scale = tl.load(old_first_scale_pointer + block_number)
        second_scale = tl.load(old_second_scale_pointer + block_number)
        tl.store(first_code_pointer + offsets, first_code, mask=mask)
        tl.store(second_code_pointer + offsets, second_code, mask=mask)
        tl.store(first_scale_pointer + block_number, first_scale)
        tl.store(second_scale_pointer + block_number, second_scale)


@triton.jit
def _encode_blockwise_moments_kernel(
    first_moment_pointer,
    second_moment_pointer,
    first_code_pointer,
    first_scale_pointer,
    second_code_pointer,
    second_scale_pointer,
    status_pointer,
    element_count,
    signed_codebook_pointer,
    unsigned_codebook_pointer,
    block_size: tl.constexpr,
):
    block_number = tl.program_id(0)
    offsets = block_number * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    first = tl.load(first_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    second = tl.load(second_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    valid_first_magnitude = tl.where(mask & ~_invalid_binary32(first), tl.abs(first), 0.0)
    valid_second_magnitude = tl.where(mask & ~_invalid_binary32(second), tl.abs(second), 0.0)
    first_scale = tl.max(valid_first_magnitude, axis=0)
    second_scale = tl.max(valid_second_magnitude, axis=0)
    normalized_first = tl.div_rn(first, tl.where(first_scale == 0.0, 1.0, first_scale))
    normalized_second = tl.div_rn(second, tl.where(second_scale == 0.0, 1.0, second_scale))
    first_bits = first.to(tl.uint32, bitcast=True)
    first_code = tl.where(
        first_scale == 0.0,
        127,
        tl.where(
            (first_bits & 0x7FFFFFFF) == 0,
            127,
            _nearest_code(normalized_first, signed_codebook_pointer),
        ),
    )
    second_code = tl.where(
        second_scale == 0.0,
        0,
        _nearest_code(normalized_second, unsigned_codebook_pointer),
    )
    tl.store(first_code_pointer + offsets, first_code, mask=mask)
    tl.store(second_code_pointer + offsets, second_code, mask=mask)
    tl.store(first_scale_pointer + block_number, first_scale)
    tl.store(second_scale_pointer + block_number, second_scale)
    invalid = (
        tl.reduce(
            ((_invalid_binary32(first) | _invalid_binary32(second) | (second < 0.0)) & mask).to(
                tl.uint32
            ),
            0,
            _add_pair,
        )
        != 0
    )
    if invalid:
        tl.atomic_or(status_pointer, 1)
