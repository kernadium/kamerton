"""Cases for the dense product kernel on Triton's CPU interpreter, run in a child process.

TRITON_INTERPRET must be set before a kernel module is imported, so the parent test starts this
module with ``python -m`` in a fresh interpreter and reads one JSON line of observations. Every
case goes through the public dense_forward, dense_backward or matrix_multiplication facade on CPU
storage, with the executable-device predicate and the tile-choice store replaced (the interpreter
needs neither), so the host's stride mapping and the kernel are checked together.

Operands are small integers, so every partial sum is exact in fp32 whatever the reduction order,
and a result must equal the float64 reference rounded once to its destination dtype, bit for bit.

The pinned interpreter keeps bf16 as raw uint16 and its tl.dot multiplies those bit patterns: it
widens only fp8 operands (triton/runtime/interpreter.py, create_dot). Here bf16 operands are widened
to fp32 the same way before the interpreter's matmul; the GPU route itself is checked on the device.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Final

import numpy
import pytest
import torch

from kamerton_triton._internal import tile_choices, torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.kernels import (
    KernelError,
    dense_backward,
    dense_forward,
    matrix_multiplication,
)
from kamerton_triton.kernels.dense import _strided_product
from tests.kernels.kernel_view_test_support import logical_bits, rank_one_view, rank_two_view

_CPU: Final = torch.device("cpu")
_ABSENT_TUNING_STORE: Final = Path(__file__).parent / "absent-tuning-store"
# Exact fp32 accumulators at the bf16 boundary: 2^127 * (1.5 + 127/256) is 0x7f7f8000, the
# binary32 midpoint whose round-to-nearest-even bf16 store is infinity.
_MIDPOINT_LEFT: Final = [2.0**127, 2.0**127]
_MIDPOINT_RIGHT: Final = [1.5, 127 / 256]
_DTYPES: Final = {"bf16": torch.bfloat16, "fp32": torch.float32}
_CONTIGUOUS: Final = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR

type Observation = dict[str, list[int]]


def _widening_dot(interpreter: ModuleType, language: ModuleType) -> Callable[..., object]:
    """The interpreter's create_dot with bf16 operands widened to fp32 first, as it does fp8."""

    original = interpreter.InterpreterBuilder.create_dot

    def widened(handle: object) -> object:
        fields = vars(handle)
        if fields["dtype"].scalar != language.bfloat16:
            return handle
        data = fields["data"]
        wide = interpreter._convert_float(data, language.bfloat16, language.float32, None)
        return interpreter.TensorHandle(
            wide.view(numpy.float32).reshape(data.shape), language.float32
        )

    def create_dot(builder: object, left: object, right: object, *rest: object) -> object:
        product: object = original(builder, widened(left), widened(right), *rest)
        return product

    return create_dot


def _values(rows: int, columns: int, seed: int) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    return [float(value) for value in torch.randint(-4, 5, (rows * columns,), generator=generator)]


def _matrix(
    shape: tuple[int, int], seed: int, dtype: str, view_class: TensorViewClass
) -> TensorView:
    values = _values(*shape, seed)
    return rank_two_view(values, shape, view_class, dtype=_DTYPES[dtype], device=_CPU)


def _reference(view: TensorView) -> torch.Tensor:
    return torch_backend.logical_tensor(view).to(torch.float64)


def _pair(result: TensorView, expected: torch.Tensor, dtype: torch.dtype) -> Observation:
    rounded = torch_backend.admit_contiguous_tensor(expected.to(dtype).contiguous())
    return {"observed": logical_bits(result), "expected": logical_bits(rounded)}


def _forward_case(dtype: str, view_class: TensorViewClass) -> Observation:
    input_view = _matrix((5, 37), 1, dtype, view_class)
    weight = _matrix((19, 37), 2, dtype, view_class)
    # Rank-one views have no transposed class; that row keeps a contiguous bias.
    bias_class = (
        _CONTIGUOUS
        if view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        else view_class
    )
    bias = rank_one_view(_values(1, 19, 3), bias_class, dtype=_DTYPES[dtype], device=_CPU)
    result = dense_forward(input_view, weight, bias)
    expected = _reference(input_view) @ _reference(weight).transpose(0, 1) + _reference(bias)
    return _pair(result.result, expected, _DTYPES[dtype])


def _backward_cases(dtype: str, view_class: TensorViewClass) -> dict[str, Observation]:
    input_view = _matrix((5, 37), 4, dtype, view_class)
    weight = _matrix((19, 37), 5, dtype, view_class)
    gradient = _matrix((5, 19), 6, dtype, view_class)
    result = dense_backward(input_view, weight, gradient)
    expected_input = _reference(gradient) @ _reference(weight)
    expected_weight = _reference(gradient).transpose(0, 1) @ _reference(input_view)
    return {
        "input_gradient": _pair(result.input_gradient, expected_input, _DTYPES[dtype]),
        "weight_gradient": _pair(result.weight_gradient, expected_weight, torch.float32),
    }


def _matrix_case(dtype: str, view_class: TensorViewClass) -> Observation:
    left = _matrix((33, 3), 7, dtype, view_class)
    right = _matrix((3, 17), 8, dtype, view_class)
    result = matrix_multiplication(left, right)
    expected = _reference(left) @ _reference(right)
    return _pair(result.result, expected, _DTYPES[dtype])


def _status(action: Callable[[], object]) -> str:
    try:
        action()
    except KernelError as error:
        return str(error.code)
    return "completed"


def _column(values: list[float], dtype: torch.dtype) -> TensorView:
    return rank_two_view(values, (len(values), 1), _CONTIGUOUS, dtype=dtype, device=_CPU)


def _row(values: list[float], dtype: torch.dtype) -> TensorView:
    return rank_two_view(values, (1, len(values)), _CONTIGUOUS, dtype=dtype, device=_CPU)


def _nonfinite_cases() -> dict[str, str]:
    bf16, fp32 = torch.bfloat16, torch.float32
    one = rank_two_view([1.0], (1, 1), _CONTIGUOUS, dtype=bf16, device=_CPU)
    return {
        "bf16-nan-operand": _status(
            lambda: matrix_multiplication(
                _row([1.0, float("nan")], bf16), _column([1.0, 1.0], bf16)
            )
        ),
        "fp32-infinite-operand": _status(
            lambda: matrix_multiplication(
                _row([1.0, 1.0], fp32), _column([float("inf"), 0.0], fp32)
            )
        ),
        "bf16-midpoint-store": _status(
            lambda: matrix_multiplication(
                _row(_MIDPOINT_LEFT, bf16), _column(_MIDPOINT_RIGHT, bf16)
            )
        ),
        # dW = dY^T X stores fp32: the same exact midpoint accumulator is finite there, and the
        # small gradient keeps dX and the bias gradient finite too.
        "fp32-store-of-the-midpoint": _status(
            lambda: dense_backward(
                _column(_MIDPOINT_LEFT, bf16), one, _column(_MIDPOINT_RIGHT, bf16)
            )
        ),
    }


def observe() -> dict[str, object]:
    """Run every case once and return its observed and expected result bits or status."""

    interpreter = importlib.import_module("triton.runtime.interpreter")
    language = importlib.import_module("triton.language")

    def store(_view: object, kernel: tile_choices.KernelTuningIdentity) -> object:
        return tile_choices.TileChoiceStore(
            _ABSENT_TUNING_STORE, {}, kernel.candidates, tuning=False
        )

    observations: dict[str, object] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            interpreter.InterpreterBuilder, "create_dot", _widening_dot(interpreter, language)
        )
        patch.setattr(tile_choices, "machine_store", store)
        # An interpreted kernel has no compiled-source cache key; the store above never reads one.
        patch.setattr(
            _strided_product,
            "kernel_tuning_identity",
            lambda module: tile_choices.KernelTuningIdentity(
                "interpreter", "interpreter", module.TILE_CANDIDATES
            ),
        )
        patch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        for dtype in _DTYPES:
            for view_class in TensorViewClass:
                suffix = f"{dtype}-{view_class.value}"
                observations[f"forward-{suffix}"] = _forward_case(dtype, view_class)
                for name, pair in _backward_cases(dtype, view_class).items():
                    observations[f"{name}-{suffix}"] = pair
                observations[f"matrix-{suffix}"] = _matrix_case(dtype, view_class)
        observations.update(_nonfinite_cases())
    return observations


if __name__ == "__main__":
    sys.stdout.write(json.dumps(observe()) + "\n")
