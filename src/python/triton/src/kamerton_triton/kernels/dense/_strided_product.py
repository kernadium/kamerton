"""Host launch of the strided tl.dot product kernel with this machine's tile choice.

dense_forward, dense_backward and matrix_multiplication describe each product as two strided
operand reads; one launch here runs it. The tile comes from the machine's tile-choice store
(_internal/tile_choices.py): a saved tuned tile, a new choice while tuning, or the kernel's
documented default, and the returned route evidence records which.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from kamerton_triton._internal import tile_choices, torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton._internal.tile_choices import (
    KernelTuningIdentity,
    TileChoiceError,
    TileChoiceEvidence,
)
from kamerton_triton.data_type import ElementDataType, TensorView

from .._launch_support import LaunchableKernel
from ..errors import KernelError, KernelErrorCode

type _TileGrid = Callable[[Mapping[str, int]], tuple[int, int]]

_AUTOTUNE_WARMUP_RUNS: Final = 5
_AUTOTUNE_TIMED_RUNS: Final = 15
_MEDIAN_QUANTILE: Final = 0.5
_NANOSECONDS_PER_MILLISECOND: Final = 1_000_000.0


def _quantile(sorted_values: Sequence[float], quantile: float) -> float:
    """Return the linearly interpolated quantile of a non-empty sorted timing sample."""

    position = quantile * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + weight * (sorted_values[upper] - sorted_values[lower])


@dataclass(frozen=True, slots=True)
class CandidateBenchmarkRuntime:
    """Host-synchronized device hooks for timing one autotune candidate."""

    synchronize: Callable[[], object]
    clear_cache: Callable[[], object]
    clock_ns: Callable[[], int]


def benchmark_kernel_candidate(
    kernel_call: Callable[[], object],
    runtime: CandidateBenchmarkRuntime,
    *,
    quantiles: Sequence[float] | None = None,
) -> float | list[float]:
    """Time one autotune candidate with fixed bounded repeats and host-synchronized wall clock.

    Device event timing on some HIP runtimes returns near-zero noise from event-elapsed queries,
    causing Triton's default do_bench to compute excessive repeats and rank tiles by event noise.
    Fixed cache-flushed repeats bracketed by explicit device synchronization keep autotuning
    bounded and select tiles by measured host-synchronized duration.
    """

    kernel_call()
    runtime.synchronize()
    for _ in range(_AUTOTUNE_WARMUP_RUNS):
        runtime.clear_cache()
        kernel_call()
    runtime.synchronize()
    samples_ms: list[float] = []
    for _ in range(_AUTOTUNE_TIMED_RUNS):
        runtime.clear_cache()
        runtime.synchronize()
        started_ns = runtime.clock_ns()
        kernel_call()
        runtime.synchronize()
        samples_ms.append((runtime.clock_ns() - started_ns) / _NANOSECONDS_PER_MILLISECOND)
    samples_ms.sort()
    if quantiles is not None:
        return [_quantile(samples_ms, quantile) for quantile in quantiles]
    return _quantile(samples_ms, _MEDIAN_QUANTILE)


class _SourceKeyedKernel(LaunchableKernel, Protocol):
    @property
    def cache_key(self) -> str: ...


class _TunedConfiguration(Protocol):
    @property
    def kwargs(self) -> Mapping[str, int]: ...

    @property
    def num_warps(self) -> int: ...

    @property
    def num_stages(self) -> int: ...


class _TileTuner(Protocol):
    @property
    def best_config(self) -> _TunedConfiguration: ...

    def __getitem__(self, grid: _TileGrid) -> Callable[..., object]: ...


class StridedProductKernelModule(Protocol):
    """The device module's product kernel, its autotuner, and its candidate and default tiles."""

    TILE_CANDIDATES: tuple[dict[str, int], ...]
    DEFAULT_TILE: dict[str, int]
    TRITON_VERSION: str

    @property
    def _strided_matrix_product_kernel(self) -> _SourceKeyedKernel: ...

    @property
    def _strided_matrix_product_autotuned_kernel(self) -> _TileTuner: ...


@dataclass(frozen=True, slots=True)
class StridedOperand:
    """One borrowed operand read as left [rows, shared] or right [shared, columns] by strides.

    A transpose is only a stride swap, so Y = X W^T, dX = dY W and dW = dY^T X all read their
    operands where they are stored.
    """

    view: TensorView
    outer_stride: int
    shared_stride: int


@dataclass(frozen=True, slots=True)
class StridedProduct:
    """result[r, c] = sum over s of left[r, s] * right[s, c], plus bias[c] when present."""

    left: StridedOperand
    right: StridedOperand
    bias: TensorView | None
    result: object
    result_dtype: ElementDataType
    nonfinite_flag: object
    extents: tuple[int, int, int]


def launch_strided_product(
    kernel_module: StridedProductKernelModule, product: StridedProduct
) -> TileChoiceEvidence:
    """Launch one product with the machine's tile for its launch key and report the tile."""

    launch_key = _launch_key(product)
    try:
        store = tile_choices.machine_store(product.left.view, kernel_tuning_identity(kernel_module))
        resolved = store.resolve_replay(launch_key, kernel_module.DEFAULT_TILE)
    except TileChoiceError as error:
        raise KernelError(KernelErrorCode.TILE_CHOICE_INVALID, str(error)) from error
    arguments, options = _launch_arguments(product)
    if resolved is None:
        tuner = kernel_module._strided_matrix_product_autotuned_kernel
        kernel_module._strided_matrix_product_autotuned_kernel[lambda tile: _grid(product, tile)](
            *arguments, **options, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
        )
        best = tuner.best_config
        tuned = {**best.kwargs, "num_warps": best.num_warps, "num_stages": best.num_stages}
        store.save(launch_key, tuned)
        return tile_choices.record_launch_evidence(store.evidence(launch_key, tuned, "tuned"))
    chosen, evidence = resolved
    kernel_module._strided_matrix_product_kernel[_grid(product, chosen)](
        *arguments, **options, **chosen, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
    )
    return tile_choices.record_launch_evidence(evidence)


def kernel_tuning_identity(kernel_module: StridedProductKernelModule) -> KernelTuningIdentity:
    """The compiler, kernel source and candidates a saved tile for this kernel depends on."""

    return KernelTuningIdentity(
        kernel_module.TRITON_VERSION,
        kernel_module._strided_matrix_product_kernel.cache_key,
        kernel_module.TILE_CANDIDATES,
    )


def _launch_arguments(product: StridedProduct) -> tuple[tuple[object, ...], dict[str, object]]:
    left, right, bias = product.left, product.right, product.bias
    bias_descriptor = None if bias is None else bias.descriptor
    arguments = (
        torch_backend._kernel_storage_tensor(left.view),
        torch_backend._kernel_storage_tensor(right.view),
        product.result if bias is None else torch_backend._kernel_storage_tensor(bias),
        product.result,
        product.nonfinite_flag,
        *product.extents,
        left.view.descriptor.storage_offset_elements,
        left.outer_stride,
        left.shared_stride,
        right.view.descriptor.storage_offset_elements,
        right.shared_stride,
        right.outer_stride,
        0 if bias_descriptor is None else bias_descriptor.storage_offset_elements,
        0 if bias_descriptor is None else bias_descriptor.strides_elements[0],
    )
    options: dict[str, object] = {
        "has_bias": bias is not None,
        "result_is_bfloat16": product.result_dtype is ElementDataType.BF16,
    }
    return arguments, options


def _grid(product: StridedProduct, tile: Mapping[str, int]) -> tuple[int, int]:
    output_rows, output_columns, _shared_extent = product.extents
    return (
        -(-output_rows // tile["block_rows"]),
        -(-output_columns // tile["block_columns"]),
    )


def _launch_key(product: StridedProduct) -> str:
    """Name what the tuned tile depends on: dtypes, bias, extents and both operand layouts."""

    left, right = product.left, product.right
    output_rows, output_columns, shared_extent = product.extents
    operand = left.view.descriptor.element_dtype.identifier
    bias = "+bias" if product.bias is not None else ""
    return (
        f"{operand}>{product.result_dtype.identifier}{bias} "
        f"{output_rows}x{output_columns}x{shared_extent} "
        f"left {left.outer_stride},{left.shared_stride} "
        f"right {right.shared_stride},{right.outer_stride}"
    )
