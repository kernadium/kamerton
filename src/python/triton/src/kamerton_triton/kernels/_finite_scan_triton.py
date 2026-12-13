"""Project-owned Triton IR for the publication finite scan over fp32 and bf16 storage."""

import triton
import triton.language as tl

from ._common_triton import _add_pair, _clear_flag_kernel, _invalid_for_destination

__all__ = ["_clear_flag_kernel", "_scan_fp32_nonfinite_kernel"]


@triton.jit(do_not_specialize=["element_count"])
def _scan_fp32_nonfinite_kernel(
    source_pointer,
    nonfinite_flag_pointer,
    element_count,
    block_size: tl.constexpr,
):
    """Widen FP32/BF16 storage exactly and aggregate its finiteness without offload."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    value = tl.load(source_pointer + logical_index, mask=mask, other=0.0).to(tl.float32)
    invalid = _invalid_for_destination(value, False) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    # This integer status aggregation neither changes payload bytes nor defines floating arithmetic.
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)
