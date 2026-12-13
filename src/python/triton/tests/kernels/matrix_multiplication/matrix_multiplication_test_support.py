"""Shared fake-device helpers and the canonical TOL-001 judge for matrix multiplication."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder
from kamerton_canonical.kernels.operators import NumericContext
from kamerton_canonical.kernels.operators import (
    matrix_multiplication as canonical_matrix_multiplication,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.kernels.matrix import _matrix_multiplication_support as support
from tests.kernels.canonical_reduction_test_support import (
    CanonicalReduction,
    recorded_tolerances,
)
from tests.kernels.kernel_launch_test_support import (
    FakeKernel,
    FakeProductKernels,
    replay_default_tiles,
)


class FakeMatrixMultiplicationModule(FakeProductKernels):
    """Record the shared product launch surface without substituting production numerics."""

    def __init__(self, *, fail: bool = False, nonfinite: bool = False) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.options: list[dict[str, object]] = []

        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def multiply(*arguments: object, **options: object) -> None:
            self.calls.append(arguments)
            self.options.append(options)
            if fail:
                raise RuntimeError("synthetic matrix-multiplication launch failure")
            result = arguments[3]
            flag = arguments[4]
            assert isinstance(result, torch.Tensor)
            assert isinstance(flag, torch.Tensor)
            result.fill_(0.25)
            if nonfinite:
                flag.fill_(1)

        super().__init__(multiply)
        self._clear_flag_kernel = FakeKernel(clear)


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeMatrixMultiplicationModule | None = None,
) -> FakeMatrixMultiplicationModule:
    """Expose only executable-device predicates and the selected fake module."""

    selected = module or FakeMatrixMultiplicationModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    replay_default_tiles(monkeypatch)
    return selected


def canonical_product(
    left: list[list[float]],
    right: list[list[float]],
    *,
    use_bfloat16_storage: bool,
) -> CanonicalReduction:
    """The canonical product in the test's store mode, judged with the reduction it records."""

    recorder = NumericTraceRecorder()
    stored = canonical_matrix_multiplication(
        np.asarray(left, dtype=np.float32),
        np.ascontiguousarray(np.transpose(np.asarray(right, dtype=np.float32))),
        NumericContext("bf16" if use_bfloat16_storage else "fp32", recorder),
        "matrix_multiplication",
    )
    (tolerance,) = recorded_tolerances(recorder).values()
    return CanonicalReduction(np.asarray(stored, dtype=np.float32), tolerance)
