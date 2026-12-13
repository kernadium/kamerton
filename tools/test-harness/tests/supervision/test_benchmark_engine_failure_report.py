"""A closed session keeps the engine's own reason when the engine published a failed report."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from kamerton_benchmark.supervision.engine_failure import (
    ReportedFailure,
    classify_engine_failure,
    inspect_reported_failure,
)

_CLOSED = "engine exited/closed output before ack"
# The shape of a real failed IREE report (outputs/report.json), with a compiler diagnostic.
_COMPILER_MESSAGE = (
    "IREE compilation failed for the forward graph\n"
    "note: see current operation\n"
    "prediction.mlir:12:3: error: failed to legalize operation 'linalg.generic'\n"
    "prediction.mlir:40:1: error: a later error"
)


def _reported(tmp_path: Path, payload: bytes | None) -> ReportedFailure:
    """The reason read from a session work folder holding this outputs/report.json, if any."""
    (tmp_path / "outputs").mkdir()
    if payload is not None:
        (tmp_path / "outputs/report.json").write_bytes(payload)
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return inspect_reported_failure(descriptor)
    finally:
        os.close(descriptor)


def test_should_add_the_engine_reason_to_the_message_when_its_failed_report_is_published(
    tmp_path: Path,
) -> None:
    # Given: a session folder whose engine published a failed report with a compiler error.
    report = {
        "status": "failed",
        "exit_code": 1,
        "error": {"reason_code": "failed", "message": _COMPILER_MESSAGE},
    }
    payload = json.dumps(report).encode()

    # When: the closed session is classified with the report's reason.
    reported = _reported(tmp_path, payload)
    code, message = classify_engine_failure("BENCH_SESSION_EOF", _CLOSED, 1, b"", reported)

    # Then: the first line and the first "error:" line join the message; the code is unchanged.
    assert code == "BENCH_SESSION_EOF"
    assert message == (
        f"{_CLOSED}; the engine's report says: IREE compilation failed for the forward graph"
        " | prediction.mlir:12:3: error: failed to legalize operation 'linalg.generic'"
    )


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(None, id="missing"),
        pytest.param(b"{not json", id="malformed"),
        pytest.param(b'{"status": "success", "error": {"message": "x"}}', id="succeeded"),
        pytest.param(b'{"status": "failed", "error": null}', id="no-message"),
    ],
)
def test_should_leave_the_message_unchanged_when_no_failed_reason_was_published(
    tmp_path: Path, payload: bytes | None
) -> None:
    # Given: a session folder whose report is missing, malformed, successful or without reason.
    # When: the closed session is classified.
    reported = _reported(tmp_path, payload)
    result = classify_engine_failure("BENCH_SESSION_EOF", _CLOSED, 1, b"", reported)

    # Then: nothing is read, and the message is today's.
    assert reported.summary is None
    assert result == ("BENCH_SESSION_EOF", _CLOSED)
