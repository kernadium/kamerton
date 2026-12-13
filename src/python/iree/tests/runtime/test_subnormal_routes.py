"""Live StableHLO subnormal flush and preservation probes on IREE CPU and ROCm HIP routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.execution_owner import KernelExecutionOwner
from kamerton_iree.kernels.execution_target import HIP_TARGET, LOCAL_TASK_TARGET
from kamerton_iree.kernels.native_ports import NativeDeviceArray
from kamerton_iree.kernels.runtime_owner import _default_runtime
from kamerton_iree.kernels.storage_port import read_device_array_to_host

_EXTENT = 16

_FP32_SUBNORMAL_MODULE = """
module @iree_fp32_subnormal_probe {
  func.func public @main(%left: tensor<16x16xf32>, %right: tensor<16x16xf32>)
      -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    %mul = stablehlo.multiply %left, %right : tensor<16x16xf32>
    %dot = stablehlo.dot_general %left, %right,
      contracting_dims = [1] x [0],
      precision = [HIGHEST, HIGHEST]
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    return %mul, %dot : tensor<16x16xf32>, tensor<16x16xf32>
  }
}
"""

_BF16_SUBNORMAL_MODULE = """
module @iree_bf16_subnormal_probe {
  func.func public @main(%left: tensor<16x16xbf16>, %right: tensor<16x16xbf16>)
      -> (tensor<16x16xbf16>, tensor<16x16xf32>) {
    %dot_f32 = stablehlo.dot_general %left, %right,
      contracting_dims = [1] x [0],
      algorithm = <
        lhs_precision_type = bf16,
        rhs_precision_type = bf16,
        accumulation_type = f32,
        lhs_component_count = 1,
        rhs_component_count = 1,
        num_primitive_operations = 1,
        allow_imprecise_accumulation = false
      >
      : (tensor<16x16xbf16>, tensor<16x16xbf16>) -> tensor<16x16xf32>
    %dot_bf16 = stablehlo.convert %dot_f32 : (tensor<16x16xf32>) -> tensor<16x16xbf16>
    return %dot_bf16, %dot_f32 : tensor<16x16xbf16>, tensor<16x16xf32>
  }
}
"""

# (left_word, right_word, expected_mul_word, expected_dot_word)
# 0x00000001 * 0x4B000000 (2^-149 * 2^23 = 2^-126 = 0x00800000) separates input DAZ from output FTZ.
_FP32_CPU_CASES = (
    (0x00000001, 0x3F800000, 0x00000000, 0x00000000),
    (0x80000001, 0x3F800000, 0x80000000, 0x00000000),
    (0x00800000, 0x3F000000, 0x00000000, 0x00000000),
    (0x00000001, 0x4B000000, 0x00000000, 0x00000000),
    (0x80000001, 0x4B000000, 0x80000000, 0x00000000),
    (0x00800000, 0x3F800000, 0x00800000, 0x00800000),
)

_FP32_HIP_CASES = (
    (0x00000001, 0x3F800000, 0x00000001, 0x00000001),
    (0x80000001, 0x3F800000, 0x80000001, 0x80000001),
    (0x00800000, 0x3F000000, 0x00400000, 0x00400000),
    (0x00000001, 0x4B000000, 0x00800000, 0x00800000),
    (0x80000001, 0x4B000000, 0x80800000, 0x80800000),
    (0x00800000, 0x3F800000, 0x00800000, 0x00800000),
)

# (left_word, right_word, expected_bf16_word, expected_fp32_word)
# 0x0001 * 0x4300 (2^-133 * 128 = 2^-126 = 0x0080) separates input DAZ from output FTZ.
_BF16_FLUSH_CASES = (
    (0x0001, 0x3F80, 0x0000, 0x00000000),
    (0x8001, 0x3F80, 0x0000, 0x00000000),
    (0x0080, 0x3F00, 0x0000, 0x00000000),
    (0x0001, 0x4300, 0x0000, 0x00000000),
    (0x8001, 0x4300, 0x0000, 0x00000000),
    (0x0080, 0x3F80, 0x0080, 0x00800000),
)


def _diagonal_fp32(word: int) -> NDArray[np.float32]:
    words = np.zeros((_EXTENT, _EXTENT), dtype=np.uint32)
    np.fill_diagonal(words, word)
    operand = words.view(np.float32)
    assert int(operand.view(np.uint32)[0, 0]) == word
    return operand


def _diagonal_bf16(word: int) -> NDArray[Any]:
    words = np.zeros((_EXTENT, _EXTENT), dtype=np.uint16)
    np.fill_diagonal(words, word)
    operand = words.view(np.dtype("bfloat16"))
    assert int(operand.view(np.uint16)[0, 0]) == word
    return operand


def _assert_diagonal_words(
    observed: NDArray[Any], expected_diagonal: int, word_dtype: type[np.uint16] | type[np.uint32]
) -> None:
    expected = np.zeros((_EXTENT, _EXTENT), dtype=word_dtype)
    np.fill_diagonal(expected, expected_diagonal)
    np.testing.assert_array_equal(observed.view(word_dtype), expected)


def _execute_probe_cases(
    module_name: str,
    module_mlir: str,
    build_operand: Callable[[int], NDArray[Any]],
    cases: tuple[tuple[int, int, int, int], ...],
) -> list[tuple[NDArray[Any], NDArray[Any], int, int]]:
    loaded = _default_runtime().loaded_exported(module_name, module_mlir)
    live = loaded.live_function()
    results: list[tuple[NDArray[Any], NDArray[Any], int, int]] = []
    for left_word, right_word, expected_first, expected_second in cases:
        first_dev, second_dev = cast(
            tuple[NativeDeviceArray, NativeDeviceArray],
            live(build_operand(left_word), build_operand(right_word)),
        )
        results.append(
            (
                read_device_array_to_host(first_dev),
                read_device_array_to_host(second_dev),
                expected_first,
                expected_second,
            )
        )
    return results


def test_should_observe_llvm_cpu_fp32_subnormal_flush_when_stablehlo_executes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the live local-task LLVM-CPU route declaring FP32 subnormal flushing.
    assert "fp32" in LOCAL_TASK_TARGET.flushes_subnormal_dtypes
    monkeypatch.setattr(execution_target._SELECTION, "current", LOCAL_TASK_TARGET)
    owner = KernelExecutionOwner()
    try:
        with owner.activate():
            # When: StableHLO FP32 multiply and dot_general run on subnormal, DAZ, and normal pairs.
            observed = _execute_probe_cases(
                "iree_fp32_subnormal_probe",
                _FP32_SUBNORMAL_MODULE,
                _diagonal_fp32,
                _FP32_CPU_CASES,
            )
    finally:
        owner.close()

    # Then: subnormal inputs (including x2^23 DAZ discriminators) and underflowing products flush
    # to zero while smallest normal times one survives.
    for mul_arr, dot_arr, expected_mul, expected_dot in observed:
        _assert_diagonal_words(mul_arr, expected_mul, np.uint32)
        _assert_diagonal_words(dot_arr, expected_dot, np.uint32)


def test_should_observe_llvm_cpu_bf16_subnormal_flush_when_stablehlo_executes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the live local-task LLVM-CPU route declaring BF16 subnormal flushing.
    assert "bf16" in LOCAL_TASK_TARGET.flushes_subnormal_dtypes
    monkeypatch.setattr(execution_target._SELECTION, "current", LOCAL_TASK_TARGET)
    owner = KernelExecutionOwner()
    try:
        with owner.activate():
            # When: StableHLO BF16->FP32 dot_general and BF16 store run on subnormal and DAZ pairs.
            observed = _execute_probe_cases(
                "iree_bf16_subnormal_probe",
                _BF16_SUBNORMAL_MODULE,
                _diagonal_bf16,
                _BF16_FLUSH_CASES,
            )
    finally:
        owner.close()

    # Then: subnormal inputs (including x128 DAZ discriminators) and underflowing products flush
    # to +0 in both BF16 and FP32 while min normal times one survives.
    for bf16_arr, fp32_arr, expected_bf16, expected_fp32 in observed:
        _assert_diagonal_words(bf16_arr, expected_bf16, np.uint16)
        _assert_diagonal_words(fp32_arr, expected_fp32, np.uint32)


@pytest.mark.rocm
def test_should_observe_rocm_hip_bf16_flush_and_fp32_preservation_when_stablehlo_executes() -> None:
    # Given: the physical ROCm HIP route declaring BF16-only subnormal flushing.
    assert HIP_TARGET.flushes_subnormal_dtypes == frozenset({"bf16"})
    owner = KernelExecutionOwner()
    try:
        with owner.activate():
            # When: StableHLO BF16 and FP32 subnormal and DAZ probes execute on the physical GPU.
            bf16_observed = _execute_probe_cases(
                "iree_bf16_subnormal_probe",
                _BF16_SUBNORMAL_MODULE,
                _diagonal_bf16,
                _BF16_FLUSH_CASES,
            )
            fp32_observed = _execute_probe_cases(
                "iree_fp32_subnormal_probe",
                _FP32_SUBNORMAL_MODULE,
                _diagonal_fp32,
                _FP32_HIP_CASES,
            )
    finally:
        owner.close()

    # Then: BF16 subnormal inputs (including x128) and underflowing products flush to +0 while
    # min normal and all FP32 subnormal/DAZ products are preserved bit-exact.
    for bf16_arr, fp32_arr, expected_bf16, expected_fp32 in bf16_observed:
        _assert_diagonal_words(bf16_arr, expected_bf16, np.uint16)
        _assert_diagonal_words(fp32_arr, expected_fp32, np.uint32)
    for mul_arr, dot_arr, expected_mul, expected_dot in fp32_observed:
        _assert_diagonal_words(mul_arr, expected_mul, np.uint32)
        _assert_diagonal_words(dot_arr, expected_dot, np.uint32)
