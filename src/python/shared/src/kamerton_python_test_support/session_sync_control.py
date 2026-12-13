"""Delayed-completion pipe driver for ordinary session RUN ACK synchronization tests."""

from __future__ import annotations

import json
import os
import select
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from kamerton_python_shared.runner.ordinary_session import PreparedSession, serve_session
from kamerton_python_shared.runner.session_wire import SessionOpen, read_frame, write_frame

_T = TypeVar("_T")
_DEFAULT_SESSION_ID = "0123456789abcdef0123456789abcdef"
_ENTER_TIMEOUT_SECONDS = 120.0
_HOLD_SECONDS = 0.15


@dataclass(frozen=True, slots=True)
class HeldSyncGate:
    """Thread barrier that holds one device completion wait until explicitly released."""

    entered: threading.Event
    release: threading.Event
    finished: threading.Event

    @classmethod
    def create(cls) -> HeldSyncGate:
        return cls(threading.Event(), threading.Event(), threading.Event())

    def block_and_run(self, complete: Callable[[], _T], *, timeout: float = 45.0) -> _T:
        self.entered.set()
        if not self.release.wait(timeout=timeout):
            raise TimeoutError("held completion gate timed out waiting for release")
        result = complete()
        self.finished.set()
        return result


def run_held_session_control(
    request_document: Mapping[str, Any],
    prepare: Callable[[SessionOpen], PreparedSession],
    gate: HeldSyncGate,
    *,
    work_limit: int,
    remaining_runs: tuple[int, ...] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run serve_session over OS pipes and prove RUN ACK stays pending while gate is held."""
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    exit_codes: list[int] = []
    errors: list[BaseException] = []

    def _serve() -> None:
        try:
            with (
                os.fdopen(in_r, "rb", buffering=0) as incoming,
                os.fdopen(out_w, "wb", buffering=0) as outgoing,
            ):
                exit_codes.append(serve_session(incoming, outgoing, prepare))
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=_serve, daemon=True)
    worker.start()
    try:
        with (
            os.fdopen(in_w, "wb", buffering=0) as to_server,
            os.fdopen(out_r, "rb", buffering=0) as from_server,
        ):
            write_frame(
                to_server,
                {
                    "kind": "open",
                    "request": dict(request_document),
                    "sequence": 0,
                    "session_id": _DEFAULT_SESSION_ID,
                    "session_work_limit": work_limit,
                },
            )
            ready = json.loads(read_frame(from_server))
            assert ready["kind"] == "ready"
            write_frame(to_server, {"kind": "run", "sequence": 1, "work_count": 1})
            assert gate.entered.wait(timeout=_ENTER_TIMEOUT_SECONDS)
            readable, _, _ = select.select([from_server.fileno()], [], [], _HOLD_SECONDS)
            assert readable == [] and not gate.finished.is_set()
            gate.release.set()
            first_ack: dict[str, Any] = json.loads(read_frame(from_server))
            assert gate.finished.is_set()
            assert first_ack["kind"] == "completed" and first_ack["completed_total_work"] == 1
            sequence = 2
            for count in remaining_runs:
                write_frame(to_server, {"kind": "run", "sequence": sequence, "work_count": count})
                follow_ack: dict[str, Any] = json.loads(read_frame(from_server))
                assert follow_ack["kind"] == "completed"
                sequence += 1
            write_frame(to_server, {"kind": "finish", "sequence": sequence})
            to_server.close()
            finished_frame: dict[str, Any] = json.loads(read_frame(from_server))
    finally:
        gate.release.set()
        worker.join(timeout=_ENTER_TIMEOUT_SECONDS)
    assert not worker.is_alive() and not errors and exit_codes == [0]
    assert finished_frame["kind"] == "finished"
    return first_ack, finished_frame
