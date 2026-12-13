"""Backend-free session fixtures: counters witness calls, not numerical conformance."""

from io import BytesIO
from typing import Self

import rfc8785
from kamerton_python_shared.runner.session_wire import SessionOpen, write_frame

SESSION_ID = "0123456789abcdef0123456789abcdef"
REQUEST = b'{"verb":"forward"}'


def opening_payload(count: int = 3) -> bytes:
    return rfc8785.dumps(
        {
            "kind": "open",
            "request": {"verb": "forward"},
            "sequence": 0,
            "session_id": SESSION_ID,
            "session_work_limit": count,
        }
    )


def session_input(commands: tuple[dict[str, object], ...], *, count: int = 3) -> BytesIO:
    incoming = BytesIO()
    payload = opening_payload(count)
    incoming.write(len(payload).to_bytes(4, "big") + payload)
    for command in commands:
        write_frame(incoming, command)
    incoming.seek(0)
    return incoming


class PreparedOperation:
    """Record loaded lifetime and irreversible calls for the shared control tests."""

    work_limit = 3

    def __init__(
        self,
        *,
        completion_delta: int = 0,
        failing: bool = False,
        allow_partial_finish: bool = False,
    ) -> None:
        self.events: list[object] = []
        self.completed_work = 0
        self.source_binding: dict[str, object] = {"source": "authenticated-by-engine"}
        self.completion_delta = completion_delta
        self.failing = failing
        self.allow_partial_finish = allow_partial_finish

    def prepare(self, opening: SessionOpen) -> Self:
        self.events.append(("prepare", opening.request_bytes))
        return self

    def run(self, count: int) -> None:
        self.events.append(("run", count))
        if self.failing:
            raise RuntimeError("engine step failed")
        self.completed_work += count + self.completion_delta

    def finish(self) -> dict[str, object]:
        self.events.append("publish")
        return {
            "name": "report",
            "contract_id": "kamerton:engine_protocol:1.0",
            "media_type": "application/json",
            "path": "outputs/report.json",
            "byte_count": "1",
            "sha256": "a" * 64,
        }

    def close(self) -> None:
        self.events.append("close")
