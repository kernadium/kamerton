"""Name an engine failure from its own evidence: a capability refusal or a memory failure.

A failed session otherwise reports only how the harness saw it end (closed early, did not exit
cleanly, timed out). Two causes are named when the engine's own evidence says so: exit status 5
is the shared taxonomy's honest capability refusal, and an allocation failure is named when the
engine's standard error carries an allocator's own out-of-memory message. Nothing else is
reclassified: a process killed without a message keeps the harness's original code, because a
kill alone does not say why. When the engine published a failed report before the session
closed, its own reason is added to the message (first line and first "error:" line); the code
stays the harness's.
"""

from __future__ import annotations

import json
import os
from importlib import import_module
from typing import NamedTuple

from ..jsonio import MAXIMUM_JSON_BYTES

UNSUPPORTED_CODE = "BENCH_ENGINE_UNSUPPORTED"
OUT_OF_MEMORY_CODE = "BENCH_ENGINE_OUT_OF_MEMORY"
# contract: spec/decisions/PROTOCOL-001.json exit_codes (5 = capability_refused).
_CAPABILITY_REFUSAL_EXIT = 5
_PROTOCOL_FAILURE_STATUS_BY_EXIT: dict[int, str] = {
    1: "failed",
    2: "usage_or_configuration_error",
    3: "non_finite",
    4: "io_or_format_error",
}
# Allocator and runtime messages of the registered languages and device stacks, lowercased:
# HIP, CUDA, XLA and IREE runtimes, C++ std::bad_alloc, Rust's global allocator, Python,
# Julia and .NET out-of-memory errors, and the C library's ENOMEM text.
_MEMORY_MARKERS = (
    "out of memory",
    "outofmemory",
    "out_of_memory",
    "hiperroroutofmemory",
    "resource_exhausted",
    "std::bad_alloc",
    "memoryerror",
    "memory allocation of",
    "cannot allocate memory",
    "failed to allocate",
)
# contract: a reason line kept in a job's error message, well under its 4096-character limit.
_LINE_CHARACTERS = 200
# contract: the ordinary protocol report byte ceiling, the shared JSON budget.
_MAXIMUM_REPORT_BYTES = MAXIMUM_JSON_BYTES


class ReportedFailure(NamedTuple):
    """Best-effort diagnostic summary plus canonical protocol decision evidence."""

    summary: str | None
    valid_failed_report: bool
    admitted_error_text: str | None = None


def _summarize_error_detail(detail: str) -> str:
    lines = detail.strip().splitlines()
    # A compiler's own diagnostic usually follows a generic first line; keep the first of each.
    kept = [lines[0], *[line for line in lines[1:] if "error:" in line][:1]]
    return " | ".join(
        "".join(character for character in line.strip() if character.isprintable())[
            :_LINE_CHARACTERS
        ]
        for line in kept
    )


def _admit_canonical_failure_report(
    payload: bytes, *, expected_exit_code: int | None
) -> tuple[bool, str | None]:
    """Admit only a canonical protocol failure report matching the observed exit status."""
    if (
        type(expected_exit_code) is not int
        or expected_exit_code not in _PROTOCOL_FAILURE_STATUS_BY_EXIT
    ):
        return False, None
    report_records = import_module("kamerton_canonical.runner.protocol.report_records")
    producer_records = import_module("kamerton_canonical.runner.protocol.producer_records")
    canonical_errors = import_module("kamerton_canonical.errors")
    try:
        report = report_records.deserialize_report(payload)
        producer_records.producer_document(payload)
    except canonical_errors.CanonicalReferenceError, ValueError, TypeError, KeyError:
        return False, None
    expected_status = _PROTOCOL_FAILURE_STATUS_BY_EXIT[expected_exit_code]
    if (
        report.exit_code != expected_exit_code
        or report.status != expected_status
        or report.error is None
        or report.refusal is not None
        or report.capabilities is not None
        or report.outputs
        or not report.verb.strip()
    ):
        return False, None
    valid_failed = report.status == "failed" and report.exit_code == 1
    return valid_failed, report.error.message


def inspect_reported_failure(
    work_fd: int, *, expected_exit_code: int | None = None
) -> ReportedFailure:
    """Read outputs/report.json, separating diagnostic prose from canonical protocol evidence."""
    try:
        outputs = os.open("outputs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=work_fd)
        try:
            descriptor = os.open("report.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=outputs)
        finally:
            os.close(outputs)
        with os.fdopen(descriptor, "rb") as stream:
            payload = stream.read(_MAXIMUM_REPORT_BYTES + 1)
        if len(payload) > _MAXIMUM_REPORT_BYTES:
            return ReportedFailure(None, False, None)
        document = json.loads(payload)
    except OSError, ValueError:
        return ReportedFailure(None, False, None)
    summary: str | None = None
    if isinstance(document, dict) and document.get("status") != "success":
        error = document.get("error")
        detail = error.get("message") if isinstance(error, dict) else None
        if isinstance(detail, str) and detail.strip():
            summary = _summarize_error_detail(detail)
    valid_failed, admitted_text = _admit_canonical_failure_report(
        payload, expected_exit_code=expected_exit_code
    )
    return ReportedFailure(summary, valid_failed, admitted_text)


# Harness-initiated deadline/cancellation codes never reclassify as engine OOM/refusal from stderr.
_HARNESS_TERMINATION_CODES = frozenset(
    {
        "BENCH_SESSION_TIMEOUT",
        "BENCH_SESSION_CLEANUP_TIMEOUT",
        "BENCH_ENGINE_TIMEOUT",
        "BENCH_CANCELLED",
    }
)


def _memory_marker_line(text: str) -> str | None:
    for line in text.splitlines():
        folded = line.casefold()
        if any(marker in folded for marker in _MEMORY_MARKERS):
            return "".join(character for character in line.strip() if character.isprintable())[
                :_LINE_CHARACTERS
            ]
    return None


def classify_engine_failure(
    code: str,
    message: str,
    exit_code: int | None,
    stderr: bytes,
    reported: ReportedFailure | None = None,
) -> tuple[str, str]:
    """The failure's code and message, naming a refusal or a memory failure the engine reported."""
    summary = reported.summary if reported is not None else None
    decision_text = reported.admitted_error_text if reported is not None else None
    with_report = (
        f"{message}; the engine's report says: {summary}" if summary is not None else message
    )
    if code in _HARNESS_TERMINATION_CODES:
        return code, with_report
    if exit_code == _CAPABILITY_REFUSAL_EXIT:
        return UNSUPPORTED_CODE, "the engine refused the request as unsupported (exit status 5)"
    if exit_code != 0:
        shown = _memory_marker_line(stderr.decode("utf-8", errors="replace")) or (
            _memory_marker_line(decision_text) if decision_text is not None else None
        )
        if shown is not None:
            return OUT_OF_MEMORY_CODE, "the engine reported running out of memory: " + shown
    return code, with_report
