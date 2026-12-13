"""Shared fake-device, layout, and canonical helpers for activation tests."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
from kamerton_canonical.data_type import immutable_float_tensor
from kamerton_canonical.kernels.graph_elementary import sigmoid
from numpy.typing import NDArray

from kamerton_triton._internal import torch_backend
from kamerton_triton.kernels import KernelError, KernelExecutionScope
from kamerton_triton.kernels.activation import _activation_support as support
from tests.kernels.kernel_launch_test_support import FakeKernel

GENERATION = "3" * 64
Float32Array = NDArray[np.float32]


def scope(batch_identity: str = "activation_batch") -> KernelExecutionScope:
    return KernelExecutionScope(batch_identity, GENERATION)


def capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected activation execution to fail")


class FakeActivationModule:
    def __init__(
        self,
        *,
        fail_operation: str | None = None,
        nonfinite_operation: str | None = None,
    ) -> None:
        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def execute(
            operation: str,
            arguments: tuple[object, ...],
            output_indices: tuple[int, ...],
            flag_index: int,
        ) -> None:
            if fail_operation == operation:
                raise RuntimeError("synthetic launch failure")
            for output_index in output_indices:
                output = arguments[output_index]
                assert isinstance(output, torch.Tensor)
                output.fill_(0.25)
            flag = arguments[flag_index]
            assert isinstance(flag, torch.Tensor)
            if nonfinite_operation == operation:
                flag.fill_(1)

        def silu_forward(*arguments: object, **_keywords: object) -> None:
            execute("silu_forward", arguments, (1,), 2)

        def silu_backward(*arguments: object, **_keywords: object) -> None:
            execute("silu_backward", arguments, (2,), 3)

        def swiglu_forward(*arguments: object, **_keywords: object) -> None:
            execute("swiglu_forward", arguments, (2,), 3)

        def swiglu_backward(*arguments: object, **_keywords: object) -> None:
            execute("swiglu_backward", arguments, (3, 4), 5)

        self._clear_flag_kernel = FakeKernel(clear)
        self._silu_forward_kernel = FakeKernel(silu_forward)
        self._silu_backward_kernel = FakeKernel(silu_backward)
        self._swiglu_forward_kernel = FakeKernel(swiglu_forward)
        self._swiglu_backward_kernel = FakeKernel(swiglu_backward)


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeActivationModule | None = None,
) -> FakeActivationModule:
    selected = module or FakeActivationModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def canonical_silu_forward(values: list[float], shape: tuple[int, ...]) -> Float32Array:
    gate = immutable_float_tensor(np.asarray(values, dtype=np.float32).reshape(shape))
    return (gate.astype(np.float64) * sigmoid(gate)).astype(np.float32)


def canonical_silu_backward(
    gate_values: list[float],
    gradient_values: list[float],
    shape: tuple[int, ...],
) -> Float32Array:
    gate = immutable_float_tensor(np.asarray(gate_values, dtype=np.float32).reshape(shape))
    gradient = np.asarray(gradient_values, dtype=np.float32).reshape(shape)
    sigmoid_gate = sigmoid(gate)
    derivative = sigmoid_gate + gate.astype(np.float64) * sigmoid_gate * (1.0 - sigmoid_gate)
    return (gradient.astype(np.float64) * derivative).astype(np.float32)


def canonical_swiglu_forward(
    up_values: list[float],
    gate_values: list[float],
    shape: tuple[int, int],
) -> Float32Array:
    up = np.asarray(up_values, dtype=np.float32).reshape(shape)
    gate = immutable_float_tensor(np.asarray(gate_values, dtype=np.float32).reshape(shape))
    silu = gate.astype(np.float64) * sigmoid(gate)
    return (up.astype(np.float64) * silu).astype(np.float32)


def canonical_swiglu_backward(
    up_values: list[float],
    gate_values: list[float],
    gradient_values: list[float],
    shape: tuple[int, int],
) -> tuple[Float32Array, Float32Array]:
    up = np.asarray(up_values, dtype=np.float32).reshape(shape)
    gate = immutable_float_tensor(np.asarray(gate_values, dtype=np.float32).reshape(shape))
    gradient = np.asarray(gradient_values, dtype=np.float32).reshape(shape)
    sigmoid_gate = sigmoid(gate)
    silu = gate.astype(np.float64) * sigmoid_gate
    derivative = sigmoid_gate + silu * (1.0 - sigmoid_gate)
    return (
        (gradient.astype(np.float64) * silu).astype(np.float32),
        (gradient.astype(np.float64) * up.astype(np.float64) * derivative).astype(np.float32),
    )


def assert_within_fp32_engine_envelope(
    actual: torch.Tensor,
    canonical: Float32Array,
    route_depth: int,
) -> None:
    """Apply a conservative pointwise fp32-vs-canonical normwise test envelope."""

    observed = actual.detach().cpu().to(torch.float64)
    expected = torch.as_tensor(canonical, dtype=torch.float64)
    error_norm = torch.linalg.vector_norm(observed - expected).item()
    reference_norm = torch.linalg.vector_norm(expected).item()
    # Provenance derived: fp32 engine evaluation is tolerance-judged against pinned f64. The
    # factor covers the stable exp/divide/product chain and changes only this focused test.
    route_factor = 32.0 * route_depth
    limit = (
        route_factor
        * torch.finfo(torch.float32).eps
        * max(reference_norm, math.sqrt(expected.numel()))
    )
    assert error_norm <= limit, (error_norm, limit)
