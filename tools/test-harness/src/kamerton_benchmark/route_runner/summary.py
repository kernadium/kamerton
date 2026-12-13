"""Atomic, fsynced, incremental summary persistence and failure formatting for run-routes."""

from __future__ import annotations

import os
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..jsonio import BenchmarkError, JsonObject, JsonValue, canonical_json_bytes, require_string
from ..preview.preview_page import write_page
from ..runtime.git_runner import HEX_OBJECT_ID_PATTERN
from ..storage.store import FileStore

SUMMARY_SCHEMA = "kamerton.route-run-summary/v1"
SUMMARY_FILENAME = "routes-summary.json"
_ERROR_SUMMARY_CHARACTERS = 3500


def fsync_directory(directory: Path) -> None:
    """Fsync a directory descriptor so an atomic rename is durable across power loss."""
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def require_clean_summary_target(store: FileStore) -> None:
    """Refuse to overwrite an existing summary or follow a symlink before starting a run."""
    target = store.root / SUMMARY_FILENAME
    if target.is_symlink():
        raise BenchmarkError("BENCH_FILE_CREATE", f"{SUMMARY_FILENAME} is a symlink")
    if target.exists():
        raise BenchmarkError(
            "BENCH_FILE_EXISTS",
            f"{SUMMARY_FILENAME} already exists; use a fresh state root",
        )


@dataclass(frozen=True, slots=True)
class SummaryContext:
    """Immutable run-level metadata embedded in every routes-summary.json snapshot."""

    device_filter: str
    tuning_fill: str
    store_path: Path | None
    workload_profile: Path | None
    selected_count: int
    source_commit: str | None = None


def _source_commit_field(source_commit: str | None) -> JsonObject:
    if source_commit is None:
        return {}
    if HEX_OBJECT_ID_PATTERN.fullmatch(source_commit) is None:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "summary source_commit must be a Git commit")
    return {"source_commit": source_commit}


def build_dry_run_summary(context: SummaryContext, routes: Sequence[JsonObject]) -> JsonObject:
    """Build the canonical dry-run routes-summary document."""
    return {
        "schema": SUMMARY_SCHEMA,
        "kind": "run_routes",
        "dry_run": True,
        "device_filter": context.device_filter,
        "tuning_fill": context.tuning_fill,
        "tuning_store": None if context.store_path is None else str(context.store_path),
        "workload_profile": (
            None if context.workload_profile is None else context.workload_profile.as_posix()
        ),
        "selected_count": len(routes),
        "succeeded_count": 0,
        "failed_count": 0,
        "summary_path": None,
        "output_path": None,
        "publication_eligible": False,
        **_source_commit_field(context.source_commit),
        "routes": cast(list[JsonValue], list(routes)),
    }


def build_summary(
    context: SummaryContext,
    route_results: Sequence[JsonObject],
    *,
    wall_duration_ns: int | None = None,
    started_at_utc: str | None = None,
    finished_at_utc: str | None = None,
) -> tuple[JsonObject, list[JsonObject]]:
    """Build the canonical routes-summary document and return the failing route entries."""
    failed_rows = [row for row in route_results if row["status"] != "succeeded"]
    summary: JsonObject = {
        "schema": SUMMARY_SCHEMA,
        "kind": "run_routes",
        "dry_run": False,
        "device_filter": context.device_filter,
        "tuning_fill": context.tuning_fill,
        "tuning_store": None if context.store_path is None else str(context.store_path),
        "workload_profile": (
            None if context.workload_profile is None else context.workload_profile.as_posix()
        ),
        "selected_count": context.selected_count,
        "succeeded_count": len(route_results) - len(failed_rows),
        "failed_count": len(failed_rows),
        "summary_path": None,
        "output_path": None,
        "publication_eligible": False,
        **_source_commit_field(context.source_commit),
        **({"started_at_utc": started_at_utc} if started_at_utc is not None else {}),
        **({"finished_at_utc": finished_at_utc} if finished_at_utc is not None else {}),
        **({"wall_duration_ns": wall_duration_ns} if wall_duration_ns is not None else {}),
        "routes": cast(list[JsonValue], list(route_results)),
    }
    return summary, failed_rows


def write_store_summary(
    root: Path, store: FileStore, summary: JsonObject, output_path: Path | None
) -> tuple[str, bytes]:
    """Atomically write routes-summary.json with file and directory fsync and temp cleanup."""
    resolved_state = store.root.resolve(strict=True)
    summary_rel = (resolved_state / SUMMARY_FILENAME).relative_to(root).as_posix()
    resolved_output = None if output_path is None else str(output_path.absolute())
    summary["summary_path"] = summary_rel
    summary["output_path"] = resolved_output
    payload = canonical_json_bytes(summary) + b"\n"
    target = store.root / SUMMARY_FILENAME
    if target.is_symlink():
        raise BenchmarkError("BENCH_FILE_CREATE", f"{SUMMARY_FILENAME} is a symlink")
    temporary = store.root / f".{SUMMARY_FILENAME}.{secrets.token_hex(6)}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    try:
        try:
            handle = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    fsync_directory(store.root)
    return summary_rel, payload


def write_output_copy(output_path: Path | None, payload: bytes) -> str | None:
    """Create the optional caller-requested --output summary copy once after all routes finish."""
    if output_path is None:
        return None
    written = write_page(output_path, payload.decode("utf-8"))
    return require_string(written["path"], "output path")


def failure_message(failed_rows: Sequence[JsonObject], total: int, summary_path: str) -> str:
    """Format a bounded CLI error message naming failing routes and the retained summary path."""
    header = f"{len(failed_rows)} of {total} routes failed (summary: {summary_path}): "
    entries = [f"{row['route_id']} ({row['error_code']})" for row in failed_rows]
    message = header + entries[0]
    for index, item in enumerate(entries[1:], start=1):
        suffix = f"; {len(entries) - index} more not listed"
        if len(message) + len("; ") + len(item) + len(suffix) > _ERROR_SUMMARY_CHARACTERS:
            return message + suffix
        message += "; " + item
    return message


def attach_prior_route_attempt(
    second_entry: JsonObject, first_entry: JsonObject, *, trigger: str
) -> JsonObject:
    """Link the final second attempt to its preserved first attempt and retry trigger."""
    return {
        **second_entry,
        "attempt_number": 2,
        "retry_trigger": trigger,
        "prior_attempt": {
            "attempt_number": 1,
            "status": first_entry["status"],
            "state_directory": first_entry["state_directory"],
            "result_bundle": first_entry["result_bundle"],
            "median_ns": first_entry["median_ns"],
            **(
                {"reason": first_entry["reason"]}
                if isinstance(first_entry.get("reason"), str)
                else {}
            ),
            "error_code": first_entry["error_code"],
            "error_message": first_entry.get("error_message"),
            **(
                {"exit_status": first_entry["exit_status"]}
                if type(first_entry.get("exit_status")) is int
                else {}
            ),
            **(
                {"wall_duration_ns": first_entry["wall_duration_ns"]}
                if type(first_entry.get("wall_duration_ns")) is int
                else {}
            ),
        },
    }


__all__ = [
    "SUMMARY_FILENAME",
    "SUMMARY_SCHEMA",
    "SummaryContext",
    "attach_prior_route_attempt",
    "build_dry_run_summary",
    "build_summary",
    "failure_message",
    "fsync_directory",
    "require_clean_summary_target",
    "write_output_copy",
    "write_store_summary",
]
