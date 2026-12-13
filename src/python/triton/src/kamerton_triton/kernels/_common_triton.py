"""Project-owned Triton IR shared by the kernel device modules.

The sum-reduction combine, strict flag initialization, the destination-range test and the
LAYOUT-001 logical addressing that every elementwise and reduction kernel uses.
"""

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
def _clear_flag_kernel(flag_pointer):
    """Initialize one strict flag without delegating a numerical write to Torch."""

    tl.store(flag_pointer, 0)


@triton.jit
def _invalid_for_destination(value, destination_is_bfloat16: tl.constexpr):
    # Provenance contract: IEEE-754 maxima and the exact binary32 midpoint (0x7f7f8000) whose
    # round-to-nearest-even bfloat16 destination is infinity instead of maximum finite 0x7f7f.
    maximum_binary32 = 3.4028234663852886e38
    invalid = (value != value) | (tl.abs(value) > maximum_binary32)
    if destination_is_bfloat16:
        bfloat16_infinity_midpoint = 3.39617752923046e38
        invalid |= tl.abs(value) >= bfloat16_infinity_midpoint
    return invalid


@triton.jit
def _logical_address(
    pointer,
    logical_index,
    layout_metadata_pointer,
    storage_offset,
    rank: tl.constexpr,
):
    """Apply the authenticated LAYOUT-001 address formula for ranks zero through eight."""

    remaining = logical_index
    address = pointer + (logical_index * 0 + storage_offset)
    for reverse_axis in tl.static_range(0, rank):
        axis = rank - reverse_axis - 1
        dimension = tl.load(layout_metadata_pointer + axis)
        stride = tl.load(layout_metadata_pointer + rank + axis)
        coordinate = remaining % dimension
        remaining = remaining // dimension
        address += coordinate * stride
    return address


@triton.jit
def _load_logical(
    pointer,
    logical_index,
    layout_metadata_pointer,
    storage_offset,
    mask,
    rank: tl.constexpr,
):
    address = _logical_address(
        pointer,
        logical_index,
        layout_metadata_pointer,
        storage_offset,
        rank,
    )
    return tl.load(address, mask=mask, other=0.0).to(tl.float32)
