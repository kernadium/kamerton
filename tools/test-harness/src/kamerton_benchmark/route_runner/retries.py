"""Deferred retry trigger classification and retry execution loop for route_runner."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, load_json
from ..results.point_retries import ExitEvidence, classify_retry_trigger
from ..storage.store import FileStore
from .summary import (
    SummaryContext,
    attach_prior_route_attempt,
    build_summary,
    write_store_summary,
)


@dataclass(frozen=True, slots=True)
class DeferredRetryLoop:
    """Shared context for persisting per-route progress and running one deferred retry pass."""

    root: Path
    store: FileStore
    context: SummaryContext
    output_path: Path | None
    run_started_utc: str
    run_started_ns: int


def route_retry_trigger(root: Path, entry: JsonObject) -> str | None:
    raw_code = entry.get("error_code")
    error_code = str(raw_code) if isinstance(raw_code, str) else None
    raw_message = entry.get("error_message")
    error_message = str(raw_message) if isinstance(raw_message, str) else None
    raw_bundle = entry.get("result_bundle")
    report: JsonObject | None = None
    if isinstance(raw_bundle, str):
        report_path = root / raw_bundle / "report.json"
        if report_path.is_file():
            report = load_json(report_path, "cell report", canonical=True, document_kind="report")
    raw_exit = entry.get("exit_status")
    exit_status = raw_exit if type(raw_exit) is int else None
    return classify_retry_trigger(
        report,
        error_code=error_code,
        error_message=error_message,
        reference_check=entry.get("reference_check"),
        exit_evidence=ExitEvidence(
            exit_status=exit_status,
            has_valid_failed_report=entry.get("has_valid_failed_report") is True,
        ),
    )


def persist_route_progress(
    loop: DeferredRetryLoop, route_results: list[JsonObject]
) -> tuple[JsonObject, list[JsonObject], str, bytes]:
    summary, failed_rows = build_summary(
        loop.context,
        route_results,
        wall_duration_ns=max(1, time.perf_counter_ns() - loop.run_started_ns),
        started_at_utc=loop.run_started_utc,
        finished_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    )
    summary_path, payload = write_store_summary(loop.root, loop.store, summary, loop.output_path)
    return summary, failed_rows, summary_path, payload


def run_deferred_route_retries[TPlan](
    loop: DeferredRetryLoop,
    plans: Sequence[TPlan],
    route_results: list[JsonObject],
    run_attempt: Callable[[TPlan], JsonObject],
) -> tuple[JsonObject, list[JsonObject], str, bytes] | None:
    latest: tuple[JsonObject, list[JsonObject], str, bytes] | None = None
    for index, plan in enumerate(plans):
        first_entry = route_results[index]
        trigger = route_retry_trigger(loop.root, first_entry)
        if trigger is None:
            continue
        second_entry = run_attempt(plan)
        route_results[index] = attach_prior_route_attempt(
            second_entry, first_entry, trigger=trigger
        )
        latest = persist_route_progress(loop, route_results)
    return latest


def route_failure_details(
    error: BenchmarkError | OSError | ValueError, wall_duration_ns: int
) -> JsonObject:
    error_code = (
        error.code
        if isinstance(error, BenchmarkError)
        else "BENCH_FILESYSTEM"
        if isinstance(error, OSError)
        else type(error).__name__
    )
    details: JsonObject = {
        "error_code": error_code,
        "error_message": str(error),
        "wall_duration_ns": wall_duration_ns,
    }
    if isinstance(error, BenchmarkError):
        if error.exit_status is not None:
            details["exit_status"] = error.exit_status
        if error.has_valid_failed_report:
            details["has_valid_failed_report"] = True
    return details


__all__ = [
    "DeferredRetryLoop",
    "persist_route_progress",
    "route_failure_details",
    "route_retry_trigger",
    "run_deferred_route_retries",
]
