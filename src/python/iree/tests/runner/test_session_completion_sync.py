"""Delayed-completion control proving IREE RUN ACK waits for the HAL status staging fence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_python_test_support.session_sync_control import (
    HeldSyncGate,
    run_held_session_control,
)
from runner.test_cyclic_train_session import _write_train_request
from runner.test_runner_cli import _run_init_fixture

from kamerton_iree._internal import iree_hal_api
from kamerton_iree._internal.iree_hal_api import NativeStagingReadModule, staging_read_runtime_api
from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.native_ports import (
    NativeHalFence,
    NativeHalFenceFactory,
    NativeHalSemaphore,
)
from kamerton_iree.runner import ordinary_session


class _HoldingFence:
    """Block the final staging-copy fence wait until released, then complete the real HAL wait."""

    def __init__(self, wrapped: NativeHalFence, gate: HeldSyncGate) -> None:
        self._wrapped = wrapped
        self._gate = gate

    def wait(self, timeout: int | None = None, deadline: int | None = None) -> bool:
        return self._gate.block_and_run(
            lambda: self._wrapped.wait(timeout=timeout, deadline=deadline)
        )


class _HoldingFenceFactory:
    def __init__(
        self,
        wrapped: NativeHalFenceFactory,
        target_batch_size: int,
        gate: HeldSyncGate,
    ) -> None:
        self._wrapped = wrapped
        self._target_batch_size = target_batch_size
        self._gate = gate
        self._target_hits = 0
        self.held_once = False

    def create_at(self, semaphore: NativeHalSemaphore, value: int) -> NativeHalFence:
        fence = self._wrapped.create_at(semaphore, value)
        if value == self._target_batch_size and not self.held_once:
            self._target_hits += 1
            # First hit at len(batch) is queue_copy's signal_semaphores (native C++ handle);
            # second hit is final_fence in iree_hal_api.py whose .wait() blocks RUN ACK.
            if self._target_hits == 2:
                self.held_once = True
                return _HoldingFence(fence, self._gate)
        return fence


def test_should_hold_run_ack_until_staging_fence_wait_completes_when_train_session_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A live IREE cyclic train session whose HAL status fence wait is held on RUN(1).
    init_dir = _run_init_fixture(tmp_path)
    train_dir = (tmp_path / "held_train").resolve()
    req_path = _write_train_request(
        init_dir, train_dir, pair_specs=((0.25, 0.5), (-0.5, 0.125)), step_count=4
    )
    request_doc: dict[str, Any] = json.loads(req_path.read_bytes())
    report_path = train_dir / "outputs/report.json"
    monkeypatch.setattr(execution_target._SELECTION, "current", execution_target.LOCAL_TASK_TARGET)
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    monkeypatch.setattr(iree_hal_api, "_buffer_is_host_mappable", lambda *_args: False)
    gate = HeldSyncGate.create()
    # One-block model has 7 parameters plus 3 step status tensors (forward, backward, advance).
    real_api = staging_read_runtime_api()
    factory = _HoldingFenceFactory(real_api.HalFence, 10, gate)

    class _HeldStagingApi:
        HalFence = factory
        MemoryType = real_api.MemoryType
        BufferUsage = real_api.BufferUsage

    monkeypatch.setattr(
        iree_hal_api,
        "staging_read_runtime_api",
        lambda: cast(NativeStagingReadModule, _HeldStagingApi()),
    )
    # When: serve_session executes RUN(1) while final_fence.wait() blocks on the status batch.
    ack, finished_frame = run_held_session_control(
        request_doc,
        lambda opening: ordinary_session._prepare("train", opening, train_dir, report_path),
        gate,
        work_limit=4,
    )
    # Then: No RUN ACK arrived while final_fence.wait() was held, and completion finished cleanly.
    assert factory.held_once
    assert ack["completed_total_work"] == 1 and finished_frame["completed_total_work"] == 1
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success"
    assert report["provenance"]["update_evidence"]["after"]["update_count"] == "1"
