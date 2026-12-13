"""Given/When/Then host contract for the shared Triton launch failure boundary.

typed_failures, finite_checked_launch and load_device_module are exercised directly on CPU
tensors, each rule with a negative control, and one residual launch fails on the host side.
"""

from __future__ import annotations

import importlib.util
from typing import NoReturn

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.kernels import KernelError, KernelErrorCode, residual_forward
from kamerton_triton.kernels._launch_support import (
    LaunchableKernel,
    load_device_module,
    typed_failures,
)
from kamerton_triton.kernels._nonfinite import finite_checked_launch
from kamerton_triton.kernels.residual import residual as residual_module
from tests.kernels.kernel_launch_test_support import FakeKernel
from tests.kernels.kernel_view_test_support import view


class _Interrupt(BaseException):
    """A non-Exception failure, such as an interrupt, that no boundary may convert."""


class _ClearFlagModule:
    """A device module double whose clear kernel zeroes the flag and records that it ran."""

    def __init__(self, events: list[str], *, clear_error: Exception | None = None) -> None:
        def clear(flag: torch.Tensor) -> None:
            events.append("clear")
            if clear_error is not None:
                raise clear_error
            flag.fill_(0)

        self._clear_flag_kernel: LaunchableKernel = FakeKernel(clear)


class _FailingResidualModule:
    """Residual device doubles: the clear kernel works and the forward launch fails."""

    def __init__(self) -> None:
        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def fail(*_arguments: object, **_keywords: object) -> NoReturn:
            raise RuntimeError("synthetic launch failure")

        self._clear_flag_kernel = FakeKernel(clear)
        self._residual_forward_kernel = FakeKernel(fail)
        self._residual_backward_kernel = FakeKernel(fail)


def _raise(error: BaseException) -> NoReturn:
    raise error


class WhenALaunchBlockRunsInsideTypedFailures:
    @pytest.mark.parametrize(
        "error",
        (
            pytest.param(RuntimeError("device fault"), id="runtime-error"),
            pytest.param(ValueError("bad launch argument"), id="value-error"),
            pytest.param(MemoryError("launch allocation"), id="memory-error"),
        ),
    )
    def should_refuse_any_other_exception_as_kernel_execution_failed(
        self, error: Exception
    ) -> None:
        # Given: a launch block that fails with an ordinary exception
        # When: the block runs inside the operation's typed failure boundary
        with pytest.raises(KernelError) as raised, typed_failures("probe_forward"):
            _raise(error)

        # Then: the refusal is typed, names the operation and keeps the original as its cause
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert str(raised.value) == f"Triton probe_forward launch failed: {error}"
        assert raised.value.__cause__ is error

    @pytest.mark.parametrize(
        "error",
        (
            pytest.param(
                KernelError(KernelErrorCode.NONFINITE, "already typed"), id="kernel-error"
            ),
            pytest.param(_Interrupt("interrupted"), id="base-exception"),
        ),
    )
    def should_pass_a_kernel_error_or_base_exception_through_unchanged(
        self, error: BaseException
    ) -> None:
        # Given: a launch block that fails with an already typed refusal or an interrupt
        # When: the block runs inside the typed failure boundary
        with pytest.raises(type(error)) as raised, typed_failures("probe_forward"):
            _raise(error)

        # Then: exactly the same object propagates, with no new cause attached
        assert raised.value is error
        assert raised.value.__cause__ is None

    def should_return_normally_when_the_block_succeeds(self) -> None:
        # Given: a launch block that completes
        completed: list[str] = []

        # When: it runs inside the typed failure boundary
        with typed_failures("probe_forward"):
            completed.append("launched")

        # Then: nothing is refused and the block's effect is kept
        assert completed == ["launched"]


class WhenAFiniteCheckedLaunchRuns:
    def should_clear_then_launch_then_refuse_a_nonfinite_status(self) -> None:
        # Given: a standalone launch whose block reports a nonfinite value in the flag
        events: list[str] = []
        flag = torch.ones((), dtype=torch.int32)

        # When: the block runs between the flag clear and the finite check
        def _launch_nonfinite() -> None:
            with finite_checked_launch(_ClearFlagModule(events), flag, None, "probe_forward"):
                events.append("launch")
                flag.fill_(1)

        with pytest.raises(KernelError) as raised:
            _launch_nonfinite()

        # Then: the clear ran first and the finite check refused the reported status
        assert events == ["clear", "launch"]
        assert raised.value.code is KernelErrorCode.NONFINITE
        assert str(raised.value) == "probe_forward encountered a nonfinite input or result"

    def should_pass_when_the_flag_stays_clear(self) -> None:
        # Given: a standalone launch whose block leaves the cleared flag untouched
        events: list[str] = []
        flag = torch.ones((), dtype=torch.int32)

        # When: the block runs between the flag clear and the finite check
        with finite_checked_launch(_ClearFlagModule(events), flag, None, "probe_forward"):
            events.append("launch")

        # Then: the flag was cleared, the launch ran and the finite check passed
        assert events == ["clear", "launch"]
        assert int(flag.item()) == 0

    def should_skip_the_finite_check_when_the_block_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a block that sets the nonfinite status and then fails, and a recorded flag read
        events: list[str] = []
        flag = torch.ones((), dtype=torch.int32)
        reads: list[object] = []
        monkeypatch.setattr(torch_backend, "read_control_flag", reads.append)
        failure = RuntimeError("launch rejected")

        # When: the block fails inside the finite-checked launch
        def _launch_failing() -> None:
            with finite_checked_launch(_ClearFlagModule(events), flag, None, "probe_forward"):
                flag.fill_(1)
                _raise(failure)

        with pytest.raises(KernelError) as raised:
            _launch_failing()

        # Then: the launch failure is refused and the flag is never read
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert raised.value.__cause__ is failure
        assert reads == []

    def should_refuse_a_failed_clear_before_the_block_runs(self) -> None:
        # Given: a clear kernel that fails
        events: list[str] = []
        failure = RuntimeError("clear rejected")
        flag = torch.ones((), dtype=torch.int32)

        # When: the finite-checked launch initializes its flag
        with (
            pytest.raises(KernelError) as raised,
            finite_checked_launch(
                _ClearFlagModule(events, clear_error=failure), flag, None, "probe_forward"
            ),
        ):
            events.append("launch")

        # Then: the clear failure is refused as a launch failure and the block never runs
        assert events == ["clear"]
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert raised.value.__cause__ is failure


class WhenAStopIterationReachesALaunchBoundary:
    """contextlib unwraps a refusal chained from a thrown StopIteration, so these pin the typed
    refusal on every path: the plain block, the flag clear, the launch block and the finite read.
    """

    def should_refuse_it_in_a_typed_failures_block_with_it_only_as_context(self) -> None:
        # Given: a launch block that raises StopIteration
        stop = StopIteration("exhausted launch arguments")

        # When: the block runs inside the typed failure boundary
        with pytest.raises(KernelError) as raised, typed_failures("probe_forward"):
            _raise(stop)

        # Then: it is refused as a launch failure, unchained, with the StopIteration as context
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert str(raised.value) == "Triton probe_forward launch failed: exhausted launch arguments"
        assert raised.value.__cause__ is None
        assert raised.value.__context__ is stop

    def should_refuse_it_from_the_flag_clear_before_the_block_runs(self) -> None:
        # Given: a clear kernel that raises StopIteration
        events: list[str] = []
        stop = StopIteration("clear stopped")
        flag = torch.ones((), dtype=torch.int32)

        # When: the finite-checked launch initializes its flag
        with (
            pytest.raises(KernelError) as raised,
            finite_checked_launch(
                _ClearFlagModule(events, clear_error=stop), flag, None, "probe_forward"
            ),
        ):
            events.append("launch")

        # Then: it is refused as a typed launch failure, not a bare RuntimeError, before the block
        assert events == ["clear"]
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert raised.value.__context__ is stop

    def should_refuse_it_from_the_launch_block_without_reading_the_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a launch block that raises StopIteration, and a recorded flag read
        events: list[str] = []
        stop = StopIteration("launch stopped")
        flag = torch.ones((), dtype=torch.int32)
        reads: list[object] = []
        monkeypatch.setattr(torch_backend, "read_control_flag", reads.append)

        # When: the block runs inside the finite-checked launch
        with (
            pytest.raises(KernelError) as raised,
            finite_checked_launch(_ClearFlagModule(events), flag, None, "probe_forward"),
        ):
            _raise(stop)

        # Then: it is refused as a typed launch failure and the flag is never read
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert raised.value.__context__ is stop
        assert reads == []

    def should_refuse_it_from_the_finite_read_after_the_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a standalone launch whose flag read raises StopIteration
        events: list[str] = []
        stop = StopIteration("read stopped")
        flag = torch.ones((), dtype=torch.int32)
        monkeypatch.setattr(torch_backend, "read_control_flag", lambda _flag: _raise(stop))

        # When: the block completes and the finite check reads the flag
        with (
            pytest.raises(KernelError) as raised,
            finite_checked_launch(_ClearFlagModule(events), flag, None, "probe_forward"),
        ):
            events.append("launch")

        # Then: it is refused as a typed launch failure, not a bare RuntimeError
        assert events == ["clear", "launch"]
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert raised.value.__context__ is stop


class WhenADeviceModuleLoadsDirectly:
    def should_return_the_module_the_import_callable_returns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a discoverable Triton runtime and an import callable returning one module
        module = object()
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

        # When: the shared loader resolves the module
        observed = load_device_module(lambda: module, "the probe module could not load")

        # Then: exactly that module is returned
        assert observed is module

    def should_let_a_failure_outside_the_loader_set_propagate_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an import callable failing with an exception outside ImportError, OSError and
        # RuntimeError
        failure = ValueError("not a loader failure")
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

        # When: the shared loader runs it
        with pytest.raises(ValueError, match="not a loader failure") as raised:
            load_device_module(lambda: _raise(failure), "the probe module could not load")

        # Then: the failure is not converted into the runtime refusal
        assert raised.value is failure

    def should_refuse_without_importing_when_the_runtime_is_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: no discoverable Triton runtime and an import callable that records each call
        imports: list[str] = []
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        def record_import() -> object:
            imports.append("imported")
            return object()

        # When: the shared loader runs
        with pytest.raises(KernelError) as raised:
            load_device_module(record_import, "the probe module could not load")

        # Then: the missing runtime is refused before any import
        assert raised.value.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE
        assert imports == []


class WhenAResidualLaunchFailsOnTheHost:
    def should_refuse_the_launch_failure_as_kernel_execution_failed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: admissible residual operands and a device module whose forward launch fails
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(residual_module, "_load_kernel_module", _FailingResidualModule)

        # When: residual forward launches its kernel
        with pytest.raises(KernelError) as raised:
            residual_forward(view([[1.0, 2.0]]), view([[3.0, 4.0]]))

        # Then: the host-side failure is refused with residual's operation name and its cause
        assert raised.value.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert (
            str(raised.value) == "Triton residual_forward launch failed: synthetic launch failure"
        )
        assert isinstance(raised.value.__cause__, RuntimeError)
