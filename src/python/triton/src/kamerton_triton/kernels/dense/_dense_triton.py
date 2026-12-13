"""Project-owned Triton IR for GRAPH-001 dense forward and backward and the standalone matmul."""

import importlib.metadata
import time
from collections.abc import Callable, Sequence

import triton
import triton.language as tl

from .._common_triton import _add_pair, _clear_flag_kernel, _invalid_for_destination
from ._strided_product import CandidateBenchmarkRuntime, benchmark_kernel_candidate

__all__ = [
    "DEFAULT_TILE",
    "TILE_CANDIDATES",
    "TRITON_VERSION",
    "_clear_flag_kernel",
    "_dense_bias_gradient_kernel",
    "_strided_matrix_product_autotuned_kernel",
    "_strided_matrix_product_kernel",
]


@triton.jit
def _rank_one_product(
    accumulator,
    left_rows,
    right_columns,
    row_inside,
    column_inside,
    shared_extent,
    left_shared_stride,
    right_shared_stride,
):
    """Add left[r, s] * right[s, c] to the fp32 tile one shared index s at a time, in order.

    Deliberate diagnostic path, not a missed tl.dot. fp32 is optional developer diagnostics;
    tl.dot on fp32 emits llvm.fmuladd, which the pinned AMD backend fuses
    even with enable_fp_fusion=False (v_fmac_f32). Rank-one updates keep every product rounded
    before its add, in shared-index order, so fp32 bits stay identical to the strict route;
    tests/kernels/dense/test_strided_product_emitted_code.py checks the emitted code.
    """

    for shared_index in tl.range(0, shared_extent):
        left = tl.load(left_rows + shared_index * left_shared_stride, mask=row_inside, other=0.0)
        right_address = right_columns + shared_index * right_shared_stride
        right = tl.load(right_address, mask=column_inside, other=0.0)
        accumulator += left[:, None] * right[None, :]
    return accumulator


@triton.jit
def _strided_matrix_product_kernel(
    left_pointer,
    right_pointer,
    bias_pointer,
    result_pointer,
    nonfinite_flag_pointer,
    output_rows,
    output_columns,
    shared_extent,
    left_storage_offset,
    left_row_stride,
    left_shared_stride,
    right_storage_offset,
    right_shared_stride,
    right_column_stride,
    bias_storage_offset,
    bias_stride,
    has_bias: tl.constexpr,
    result_is_bfloat16: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
    block_shared: tl.constexpr,
):
    """result[r, c] = sum over s of left[r, s] * right[s, c], plus bias[c], stored once.

    The operands are strided views, so one kernel serves Y = X W^T, dX = dY W and dW = dY^T X and
    the standalone [M,K] x [K,N] product; the result is a fresh row-major array. Each program owns
    one output tile and walks the shared dimension in index order.
    """

    num_pid_m = tl.cdiv(output_rows, block_rows)
    num_pid_n = tl.cdiv(output_columns, block_columns)
    pid = tl.program_id(0) + tl.program_id(1) * num_pid_m
    group_size_m = 8
    num_pid_in_group = group_size_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    group_size = tl.minimum(num_pid_m - first_pid_m, group_size_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size)
    pid_n = (pid % num_pid_in_group) // group_size
    rows = pid_m * block_rows + tl.arange(0, block_rows)
    columns = pid_n * block_columns + tl.arange(0, block_columns)
    row_inside = rows < output_rows
    column_inside = columns < output_columns
    left_rows = left_pointer + left_storage_offset + rows * left_row_stride
    right_columns = right_pointer + right_storage_offset + columns * right_column_stride
    accumulator = tl.zeros((block_rows, block_columns), dtype=tl.float32)
    if left_pointer.dtype.element_ty == tl.bfloat16:
        shared = tl.arange(0, block_shared)
        for shared_start in tl.range(0, shared_extent, block_shared):
            shared_index = shared_start + shared
            shared_inside = shared_index < shared_extent
            left = tl.load(
                left_rows[:, None] + shared_index[None, :] * left_shared_stride,
                mask=row_inside[:, None] & shared_inside[None, :],
                other=0.0,
            )
            right = tl.load(
                right_columns[None, :] + shared_index[:, None] * right_shared_stride,
                mask=shared_inside[:, None] & column_inside[None, :],
                other=0.0,
            )
            # NUMERICS-001: bf16 operands, an fp32 accumulator (gfx11: v_wmma_f32_16x16x16_bf16).
            # A bf16 product is exact in fp32, so no product is rounded on this route.
            accumulator = tl.dot(left, right, accumulator)
    else:
        accumulator = _rank_one_product(
            accumulator,
            left_rows,
            right_columns,
            row_inside,
            column_inside,
            shared_extent,
            left_shared_stride,
            right_shared_stride,
        )
    if has_bias:
        # NUMERICS-001 graph_operator_store_topology.biased_output_head: the bias joins the
        # wide accumulator before the output's single store; the pre-bias product is never stored.
        bias_address = bias_pointer + bias_storage_offset + columns * bias_stride
        accumulator += tl.load(bias_address, mask=column_inside, other=0.0).to(tl.float32)[None, :]
    inside = row_inside[:, None] & column_inside[None, :]
    result_address = result_pointer + rows[:, None] * output_columns + columns[None, :]
    tl.store(result_address, accumulator, mask=inside)
    # A nonfinite operand or bias reaches the accumulator through IEEE propagation (NaN, or an
    # infinity that stays infinite or becomes NaN), so the stored values decide the flag. Finite
    # tiles skip the atomic; one word per launch serializes only nonfinite ones.
    invalid = inside & _invalid_for_destination(accumulator, result_is_bfloat16)
    if tl.reduce(invalid.to(tl.int32), None, _add_pair) != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


def _tile_candidate(
    rows: int,
    columns: int,
    shared: int,
    warps: int,
    stages: int = 2,
    waves_per_eu: int | None = None,
) -> dict[str, int]:
    candidate = {
        "block_rows": rows,
        "block_columns": columns,
        "block_shared": shared,
        "num_warps": warps,
        "num_stages": stages,
    }
    if waves_per_eu is not None:
        candidate["waves_per_eu"] = waves_per_eu
    return candidate


# Candidate tiles (rows x columns x shared depth, warps, software-pipeline stages, optional
# occupancy hint) that Triton's autotuner times once per machine and launch key. Provenance
# derived: every side is a multiple of the 16-wide matrix instruction; the chosen tile is
# measured_for_named_target, saved under the device's store identity (_internal/tile_choices.py).
# A tile changes speed, not values: each program still owns whole outputs and walks the shared
# dimension in index order.
TILE_CANDIDATES = tuple(
    _tile_candidate(*spec)
    for spec in (
        (32, 32, 32, 4, 2, None),
        (64, 32, 32, 4, 2, None),
        (32, 64, 32, 4, 2, None),
        (64, 64, 32, 4, 2, None),
        (64, 64, 64, 8, 2, None),
        (128, 64, 32, 8, 2, None),
        (64, 128, 32, 8, 2, None),
        (128, 128, 32, 8, 2, None),
        (64, 64, 64, 4, 2, None),
        (64, 128, 64, 4, 1, 2),
        (128, 64, 64, 4, 1, 2),
        (128, 128, 32, 4, 2, None),
        (128, 128, 64, 8, 2, None),
    )
)

# Provenance runtime_query: the installed Triton distribution that compiles and tunes these kernels;
# saved tiles are keyed by it.
TRITON_VERSION = importlib.metadata.version("triton")

# Provenance derived: a conservative tile that fits any GPU rather than this one's best: the
# smallest candidate, 4 KB of bf16 operand tiles per pipeline stage and Triton's default 4 warps.
# A launch key runs it until a tuning process saves a measured tile, and reports choice_source.
DEFAULT_TILE = TILE_CANDIDATES[0]


def _benchmark_candidate(
    kernel_call: Callable[[], object], quantiles: Sequence[float] | None = None
) -> float | list[float]:
    driver = triton.runtime.driver.active
    device_interface = driver.get_device_interface()
    cache = driver.get_empty_cache_for_benchmark()
    return benchmark_kernel_candidate(
        kernel_call,
        CandidateBenchmarkRuntime(
            synchronize=device_interface.synchronize,
            clear_cache=lambda: driver.clear_cache(cache),
            clock_ns=time.perf_counter_ns,
        ),
        quantiles=quantiles,
    )


_strided_matrix_product_autotuned_kernel = triton.autotune(
    configs=[
        triton.Config(
            {
                name: candidate[name]
                for name in ("block_rows", "block_columns", "block_shared", "waves_per_eu")
                if name in candidate
            },
            num_warps=candidate["num_warps"],
            num_stages=candidate["num_stages"],
        )
        for candidate in TILE_CANDIDATES
    ],
    key=[
        "output_rows",
        "output_columns",
        "shared_extent",
        "left_row_stride",
        "left_shared_stride",
        "right_shared_stride",
        "right_column_stride",
        "has_bias",
    ],
    do_bench=_benchmark_candidate,
)(_strided_matrix_product_kernel)


@triton.jit
def _dense_bias_gradient_kernel(
    result_gradient_pointer,
    bias_gradient_pointer,
    nonfinite_flag_pointer,
    batch_size,
    gradient_storage_offset,
    gradient_row_stride,
    gradient_column_stride,
):
    output_column = tl.program_id(0)
    accumulator = 0.0
    nonfinite = False
    for batch_index in tl.range(0, batch_size):
        gradient_address = (
            result_gradient_pointer
            + gradient_storage_offset
            + batch_index * gradient_row_stride
            + output_column * gradient_column_stride
        )
        gradient = tl.load(gradient_address).to(tl.float32)
        accumulator += gradient
        nonfinite |= gradient != gradient
    tl.store(bias_gradient_pointer + output_column, accumulator)
    # Contract-derived IEEE-754 maximum-finite binary32 magnitude. The limit changes only if the
    # fp32 parameter-gradient store selected by NUMERICS-001 changes.
    maximum_binary32 = 3.4028234663852886e38
    nonfinite |= (accumulator != accumulator) | (tl.abs(accumulator) > maximum_binary32)
    if nonfinite:
        tl.atomic_or(nonfinite_flag_pointer, 1)
