"""Project-owned Triton IR for standalone SiLU and compound SwiGLU operations."""

import triton
import triton.language as tl

from .._common_triton import _add_pair, _clear_flag_kernel, _invalid_for_destination, _load_logical

__all__ = [
    "_clear_flag_kernel",
    "_silu_backward_kernel",
    "_silu_forward_kernel",
    "_swiglu_backward_kernel",
    "_swiglu_forward_kernel",
]


@triton.jit
def _stable_sigmoid(value):
    """Evaluate sigmoid with a never-positive exponential argument on either branch."""

    nonnegative = value >= 0.0
    positive_exponential = tl.exp(-tl.where(nonnegative, value, 0.0))
    positive = 1.0 / (1.0 + positive_exponential)
    negative_exponential = tl.exp(tl.where(nonnegative, 0.0, value))
    negative = negative_exponential / (1.0 + negative_exponential)
    return tl.where(nonnegative, positive, negative)


@triton.jit(do_not_specialize=["element_count"])
def _silu_forward_kernel(
    gate_projection_pointer,
    silu_gate_pointer,
    nonfinite_flag_pointer,
    gate_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    gate_storage_offset,
    rank: tl.constexpr,
    block_size: tl.constexpr,
):
    """Evaluate stable SiLU in fp32 and perform its declared activation store."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    gate_projection = _load_logical(
        gate_projection_pointer,
        logical_index,
        gate_layout_pointer,
        gate_storage_offset,
        mask,
        rank,
    )
    sigmoid_gate = _stable_sigmoid(gate_projection)
    silu_gate = gate_projection * sigmoid_gate
    tl.store(silu_gate_pointer + logical_index, silu_gate, mask=mask)
    invalid = (
        _invalid_for_destination(gate_projection, False)
        | _invalid_for_destination(sigmoid_gate, False)
        | _invalid_for_destination(silu_gate, destination_is_bfloat16)
    ) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _silu_backward_kernel(
    gate_projection_pointer,
    result_gradient_pointer,
    input_gradient_pointer,
    nonfinite_flag_pointer,
    gate_layout_pointer,
    gradient_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    gate_storage_offset,
    gradient_storage_offset,
    rank: tl.constexpr,
    block_size: tl.constexpr,
):
    """Recompute stable SiLU's derivative in fp32 and store its input gradient."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    gate_projection = _load_logical(
        gate_projection_pointer,
        logical_index,
        gate_layout_pointer,
        gate_storage_offset,
        mask,
        rank,
    )
    result_gradient = _load_logical(
        result_gradient_pointer,
        logical_index,
        gradient_layout_pointer,
        gradient_storage_offset,
        mask,
        rank,
    )
    sigmoid_gate = _stable_sigmoid(gate_projection)
    complement = 1.0 - sigmoid_gate
    derivative = sigmoid_gate + (gate_projection * sigmoid_gate) * complement
    input_gradient = result_gradient * derivative
    tl.store(input_gradient_pointer + logical_index, input_gradient, mask=mask)
    invalid = (
        _invalid_for_destination(gate_projection, False)
        | _invalid_for_destination(result_gradient, False)
        | _invalid_for_destination(sigmoid_gate, False)
        | _invalid_for_destination(complement, False)
        | _invalid_for_destination(derivative, False)
        | _invalid_for_destination(input_gradient, destination_is_bfloat16)
    ) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _swiglu_forward_kernel(
    up_projection_pointer,
    gate_projection_pointer,
    gated_activation_pointer,
    nonfinite_flag_pointer,
    up_layout_pointer,
    gate_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    up_storage_offset,
    gate_storage_offset,
    block_size: tl.constexpr,
):
    """Store up * (gate * sigmoid(gate)) once; ARCH-001/NUMERICS-001 compound boundary."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    up_projection = _load_logical(
        up_projection_pointer, logical_index, up_layout_pointer, up_storage_offset, mask, 2
    )
    gate_projection = _load_logical(
        gate_projection_pointer, logical_index, gate_layout_pointer, gate_storage_offset, mask, 2
    )
    sigmoid_gate = _stable_sigmoid(gate_projection)
    silu_gate = gate_projection * sigmoid_gate
    gated_activation = up_projection * silu_gate
    tl.store(gated_activation_pointer + logical_index, gated_activation, mask=mask)
    invalid = (
        _invalid_for_destination(up_projection, False)
        | _invalid_for_destination(gate_projection, False)
        | _invalid_for_destination(sigmoid_gate, False)
        | _invalid_for_destination(silu_gate, False)
        | _invalid_for_destination(gated_activation, destination_is_bfloat16)
    ) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _swiglu_backward_kernel(
    up_projection_pointer,
    gate_projection_pointer,
    result_gradient_pointer,
    up_gradient_pointer,
    gate_gradient_pointer,
    nonfinite_flag_pointer,
    up_layout_pointer,
    gate_layout_pointer,
    gradient_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    up_storage_offset,
    gate_storage_offset,
    gradient_storage_offset,
    block_size: tl.constexpr,
):
    """Reverse the ARCH-001/NUMERICS-001 compound with one store per gradient.

    up_gradient = result_gradient * (gate_projection * sigmoid(gate_projection))
    gate_gradient = result_gradient * up_projection * SiLU'(gate_projection)
    """

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    up_projection = _load_logical(
        up_projection_pointer, logical_index, up_layout_pointer, up_storage_offset, mask, 2
    )
    gate_projection = _load_logical(
        gate_projection_pointer, logical_index, gate_layout_pointer, gate_storage_offset, mask, 2
    )
    result_gradient = _load_logical(
        result_gradient_pointer,
        logical_index,
        gradient_layout_pointer,
        gradient_storage_offset,
        mask,
        2,
    )
    sigmoid_gate = _stable_sigmoid(gate_projection)
    silu_gate = gate_projection * sigmoid_gate
    complement = 1.0 - sigmoid_gate
    silu_derivative = sigmoid_gate + silu_gate * complement
    wide_silu_gradient = result_gradient * up_projection
    up_gradient = result_gradient * silu_gate
    gate_gradient = wide_silu_gradient * silu_derivative
    tl.store(up_gradient_pointer + logical_index, up_gradient, mask=mask)
    tl.store(gate_gradient_pointer + logical_index, gate_gradient, mask=mask)
    invalid = (
        _invalid_for_destination(up_projection, False)
        | _invalid_for_destination(silu_gate, False)
        | _invalid_for_destination(gate_projection, False)
        | _invalid_for_destination(result_gradient, False)
        | _invalid_for_destination(sigmoid_gate, False)
        | _invalid_for_destination(complement, False)
        | _invalid_for_destination(silu_derivative, False)
        | _invalid_for_destination(wide_silu_gradient, False)
        | _invalid_for_destination(up_gradient, destination_is_bfloat16)
        | _invalid_for_destination(gate_gradient, destination_is_bfloat16)
    ) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)
