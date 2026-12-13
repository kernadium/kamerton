"""Given/When/Then tests for explicit graph-phase finite status aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.kernels._nonfinite import (
    ClearFlagKernelModule,
    begin_nonfinite_phase,
    complete_nonfinite_phase,
    initialize_nonfinite_flag,
    require_finite_or_defer,
    select_nonfinite_flag,
)
from tests.kernels.kernel_launch_test_support import consume_compile_policy


@dataclass(slots=True)
class _Flag:
    value: int


class _ClearKernel:
    def __init__(self) -> None:
        self.call_count = 0

    def __getitem__(self, grid: tuple[int, ...]) -> _ClearKernel:
        assert grid == (1,)
        return self

    def __call__(self, flag: object, **keywords: object) -> None:
        assert consume_compile_policy(keywords) == {}
        assert type(flag) is _Flag
        flag.value = 0
        self.call_count += 1


class _KernelModule:
    def __init__(self) -> None:
        self._clear_flag_kernel = _ClearKernel()


def _view() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.tensor((1.0,), dtype=torch.float32))


class WhenNonfiniteStatusSpansOneEnginePhase:
    def should_preserve_an_early_flag_when_later_launches_are_finite(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one phase flag and a retained host-read observer
        flag = _Flag(99)
        reads: list[int] = []
        monkeypatch.setattr(torch_backend, "allocate_control_flag", lambda _view: flag)

        def read_control_flag(observed: object) -> int:
            assert observed is flag
            reads.append(flag.value)
            return flag.value

        monkeypatch.setattr(torch_backend, "read_control_flag", read_control_flag)
        reference = _view()
        phase = begin_nonfinite_phase(reference)
        module = _KernelModule()
        selected = select_nonfinite_flag(reference, phase)

        # When: the first launch flags an intermediate and a later finite launch reuses status
        initialize_nonfinite_flag(cast(ClearFlagKernelModule, module), selected, phase)
        flag.value = 1
        require_finite_or_defer(selected, phase, "early_operation")
        initialize_nonfinite_flag(cast(ClearFlagKernelModule, module), selected, phase)
        require_finite_or_defer(selected, phase, "later_finite_operation")
        with pytest.raises(KernelError) as captured:
            complete_nonfinite_phase(phase, "engine.forward")

        # Then: no operator synchronized or cleared the flag, and the one phase read refuses
        assert module._clear_flag_kernel.call_count == 1
        assert reads == [1]
        assert captured.value.code is KernelErrorCode.NONFINITE

    def should_keep_standalone_kernel_status_validation_immediate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one standalone flag whose simulated kernel reports a nonfinite value
        flag = _Flag(99)
        reads: list[int] = []
        monkeypatch.setattr(torch_backend, "allocate_control_flag", lambda _view: flag)

        def read_control_flag(observed: object) -> int:
            value = cast(_Flag, observed).value
            reads.append(value)
            return value

        monkeypatch.setattr(torch_backend, "read_control_flag", read_control_flag)
        module = _KernelModule()
        selected = select_nonfinite_flag(_view(), None)
        initialize_nonfinite_flag(cast(ClearFlagKernelModule, module), selected, None)
        flag.value = 1

        # When: an ordinary standalone wrapper reaches its strict publication barrier
        with pytest.raises(KernelError) as captured:
            require_finite_or_defer(selected, None, "standalone_operation")

        # Then: that call reads immediately and returns the existing typed refusal
        assert module._clear_flag_kernel.call_count == 1
        assert reads == [1]
        assert captured.value.code is KernelErrorCode.NONFINITE
