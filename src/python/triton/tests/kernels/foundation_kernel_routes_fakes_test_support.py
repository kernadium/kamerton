"""Structural device doubles for the residual and RMSNorm host launch boundaries.

Each fake kernel module stands behind one operator's lazy kernel-module seam, together with the
executable-device predicate, exactly as the existing contract tests install their fakes. A fake
launch consumes the strict compile option (FakeKernel wraps it with strict_launch), records the
scalar launch arguments it received, fills its output slots with a fixed value, and can simulate a
launch failure or a nonfinite status report. No numerical work is done or claimed: the tests
assert what the host wrapper launched and published, never arithmetic. Every doubled operand is
CPU storage, so these cases behave the same on a host with or without a visible GPU.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView
from tests.kernels.kernel_launch_test_support import FakeKernel

RESULT_VALUE: Final = 0.25
STATISTIC_VALUE: Final = 1.0


def _clear(flag: torch.Tensor) -> None:
    flag.fill_(0)


def _fill(arguments: tuple[object, ...], slot: int, value: float) -> torch.Tensor:
    output = arguments[slot]
    assert isinstance(output, torch.Tensor)
    output.fill_(value)
    return output


def _report_status(flag: object, *, nonfinite: bool) -> None:
    assert isinstance(flag, torch.Tensor)
    if nonfinite:
        flag.fill_(1)


def _filler(output_slot: int, flag_slot: int, value: float) -> Callable[..., None]:
    def launch(*arguments: object) -> None:
        _fill(arguments, output_slot, value)
        _report_status(arguments[flag_slot], nonfinite=False)

    return launch


class FakeResidualModule:
    """Residual double: forward fills launch slot 2, backward fills slots 1 and 2."""

    def __init__(self, *, fail: bool = False, nonfinite: bool = False) -> None:
        self.scalars: list[tuple[object, ...]] = []
        self.outputs: list[torch.Tensor] = []
        self._fail = fail
        self._nonfinite = nonfinite
        self._clear_flag_kernel = FakeKernel(_clear)
        self._residual_forward_kernel = FakeKernel(self._forward)
        self._residual_backward_kernel = FakeKernel(self._backward)

    def _forward(self, *arguments: object, **_keywords: object) -> None:
        self._execute(arguments, (2,))

    def _backward(self, *arguments: object, **_keywords: object) -> None:
        self._execute(arguments, (1, 2))

    def _execute(self, arguments: tuple[object, ...], output_slots: tuple[int, ...]) -> None:
        if self._fail:
            raise RuntimeError("synthetic residual launch failure")
        self.outputs.extend(_fill(arguments, slot, RESULT_VALUE) for slot in output_slots)
        _report_status(arguments[3], nonfinite=self._nonfinite)
        self.scalars.append(arguments[4:])


class FakeRmsNormModule:
    """RMSNorm double with a forward launch-failure seam and a backward nonfinite seam."""

    def __init__(self, *, fail_forward: bool = False, nonfinite_backward: bool = False) -> None:
        self._fail_forward = fail_forward
        self._nonfinite_backward = nonfinite_backward
        self._clear_flag_kernel = FakeKernel(_clear)
        self._rms_norm_forward_kernel = FakeKernel(self._forward)
        self._rms_norm_input_gradient_kernel = FakeKernel(self._input_gradient)
        self._rms_norm_scale_gradient_kernel = FakeKernel(_filler(3, 4, RESULT_VALUE))

    def _forward(self, *arguments: object, **keywords: object) -> None:
        if self._fail_forward:
            raise RuntimeError("synthetic RMSNorm forward launch failure")
        _fill(arguments, 3, RESULT_VALUE)
        if keywords["retain_statistics"]:
            _fill(arguments, 4, STATISTIC_VALUE)
            _fill(arguments, 5, STATISTIC_VALUE)
        _report_status(arguments[6], nonfinite=False)

    def _input_gradient(self, *arguments: object, **_keywords: object) -> None:
        _fill(arguments, 4, RESULT_VALUE)
        _report_status(arguments[5], nonfinite=self._nonfinite_backward)


def install_route(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    seam: str,
    module: object,
) -> None:
    """Expose the executable-device predicate and one operator's lazy kernel-module seam."""

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(owner, seam, lambda: module)


def record_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every tensor that crosses the canonical result-publication boundary."""

    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


def stale_binding(view: TensorView) -> None:
    """Change one admitted binding's live metadata so reauthentication must refuse it."""

    tensor = torch_backend.logical_tensor(view)
    tensor.resize_(tensor.numel() + 1)
