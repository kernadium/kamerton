"""Path-free canonical run-duration summary export for pinned results commits."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from ..checksum_files import ChecksumFileSpec, write_checksum_file_at
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    open_authenticated_directory,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..runtime.git_runner import HEX_OBJECT_ID_PATTERN
from ..runtime.standalone_cpu_build import STANDALONE_CPU_BUILD_FIELD
from ..storage.store import FileStore

RUN_DURATIONS_EXPORT_SCHEMA = "kamerton.run-durations-export/v1"
_ROUTE_SUMMARY_SCHEMA = "kamerton.route-run-summary/v1"
_NS_PER_SECOND = 1_000_000_000
_UTC_TOLERANCE_NS = 2 * _NS_PER_SECOND
_MAX_WALL_NS = (1 << 62) - 1
_PATH_FREE_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UTC_ISO_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
RUN_ROUTES_STATUSES = frozenset({"succeeded", "failed"})
NON_EXECUTED_TRAINING_STATUSES = frozenset(
    {"planned", "skipped_after_route_stop", "not_attempted_at_this_size"}
)
EXECUTED_TRAINING_STATUSES = frozenset(
    {"completed", "stopped_at_step_safety_limit", "stopped_at_scored_run_budget", "failed"}
)
TRAINING_POINT_STATUSES = NON_EXECUTED_TRAINING_STATUSES | EXECUTED_TRAINING_STATUSES


def _require_path_free_token(raw: JsonValue, label: str) -> str:
    text = require_string(raw, label)
    if ".." in text or _PATH_FREE_TOKEN_PATTERN.fullmatch(text) is None:
        raise BenchmarkError("BENCH_RUN_DURATIONS", f"{label} must be a path-free identifier token")
    return text


def _require_allowed_status(raw: JsonValue, allowed: frozenset[str], label: str) -> str:
    text = require_string(raw, label)
    if text not in allowed:
        raise BenchmarkError("BENCH_RUN_DURATIONS", f"unsupported {label}: {text!r}")
    return text


def parse_canonical_run_summary_bytes(raw: bytes) -> JsonObject:
    """Parse one canonical run summary or command envelope JSON payload."""
    stripped = raw[:-1] if raw.endswith(b"\n") and not raw.endswith(b"\n\n") else raw
    if len(stripped) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError("BENCH_JSON_SIZE", "run summary exceeds maximum JSON size")
    doc = parse_json_bytes(stripped, "run summary")
    if canonical_json_bytes(doc) != stripped:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "run summary must be canonical JSON")
    if doc.get("schema") == "kamerton.benchmark-command-envelope/v1":
        return require_object(doc.get("data"), "command envelope data")
    return doc


def _parse_utc_ns(raw: JsonValue, label: str) -> int:
    text = require_string(raw, label)
    if _UTC_ISO_PATTERN.fullmatch(text) is None:
        raise ValueError(f"{label} must be a canonical UTC ISO-8601 timestamp ending with Z")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"invalid {label}: {text!r}") from error
    utc_dt = parsed.astimezone(UTC)
    return int(utc_dt.timestamp()) * _NS_PER_SECOND + utc_dt.microsecond * 1_000


def validated_summary_utc_span(
    summary: JsonObject, wall_duration_ns: int
) -> tuple[int, int] | None:
    """Validate paired UTC timestamps against monotonic wall_duration_ns and return (start, end)."""
    has_start = "started_at_utc" in summary and summary["started_at_utc"] is not None
    has_finish = "finished_at_utc" in summary and summary["finished_at_utc"] is not None
    if has_start != has_finish:
        raise ValueError("run summary must provide both started_at_utc and finished_at_utc")
    if not has_start:
        return None
    start_ns = _parse_utc_ns(summary["started_at_utc"], "started_at_utc")
    finish_ns = _parse_utc_ns(summary["finished_at_utc"], "finished_at_utc")
    if finish_ns < start_ns:
        raise ValueError("run summary finished_at_utc precedes started_at_utc")
    if abs((finish_ns - start_ns) - wall_duration_ns) > _UTC_TOLERANCE_NS:
        raise ValueError("run summary UTC span contradicts its recorded monotonic wall_duration_ns")
    return start_ns, finish_ns


def sanitize_attempt_timing(entry: JsonObject, *, label: str) -> tuple[JsonObject, int, int]:
    """Validate one attempt + optional prior_attempt and return (sanitized, ns, count)."""
    wall_ns = require_integer(entry.get("wall_duration_ns"), 1, _MAX_WALL_NS, label)
    sanitized: JsonObject = {"wall_duration_ns": wall_ns}
    raw_attempt = entry.get("attempt_number")
    raw_prior = entry.get("prior_attempt")
    if raw_prior is None:
        if raw_attempt is not None:
            sanitized["attempt_number"] = require_integer(
                raw_attempt, 1, 1, f"{label} attempt_number"
            )
        return sanitized, wall_ns, 1
    prior = require_object(raw_prior, f"{label} prior_attempt")
    if "prior_attempt" in prior:
        raise ValueError(f"{label} prior_attempt must not carry a nested prior_attempt")
    sanitized["attempt_number"] = require_integer(raw_attempt, 2, 2, f"{label} attempt_number")
    prior_attempt_num = require_integer(
        prior.get("attempt_number"), 1, 1, f"{label} prior_attempt attempt_number"
    )
    prior_wall = require_integer(
        prior.get("wall_duration_ns"), 1, _MAX_WALL_NS, f"{label} prior attempt wall_duration_ns"
    )
    sanitized["prior_attempt"] = {
        "attempt_number": prior_attempt_num,
        "wall_duration_ns": prior_wall,
    }
    return sanitized, wall_ns + prior_wall, 2


def _sanitize_route_entries(summary: JsonObject, summary_wall: int) -> list[JsonValue]:
    entries_sum = 0
    sanitized_routes: list[JsonValue] = []
    for item in require_array(summary.get("routes"), "run_routes routes"):
        row = require_object(item, "route entry")
        route_id = _require_path_free_token(row.get("route_id"), "route_id")
        if STANDALONE_CPU_BUILD_FIELD in row:
            raise BenchmarkError(
                "BENCH_PUBLICATION_INELIGIBLE",
                f"route {route_id} used --standalone-cpu-build; standalone CPU run durations "
                "are never publishable",
            )
        status = _require_allowed_status(row.get("status"), RUN_ROUTES_STATUSES, "route status")
        timing, entry_ns, _count = sanitize_attempt_timing(
            row, label=f"route {route_id} wall_duration_ns"
        )
        entries_sum += entry_ns
        sanitized_routes.append({"route_id": route_id, "status": status, **timing})
    if summary_wall < entries_sum:
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS",
            "run_routes summary wall_duration_ns is smaller than the sum of its route durations",
        )
    return sanitized_routes


def _sanitize_training_routes(summary: JsonObject, summary_wall: int) -> list[JsonValue]:
    entries_sum = 0
    sanitized_routes: list[JsonValue] = []
    for route_item in require_array(summary.get("routes"), "training_run routes"):
        route_row = require_object(route_item, "training route")
        route_id = _require_path_free_token(route_row.get("route_id"), "route_id")
        sanitized_points: list[JsonValue] = []
        for point_item in require_array(route_row.get("points"), "training route points"):
            point = require_object(point_item, "training point")
            status = _require_allowed_status(
                point.get("status"), TRAINING_POINT_STATUSES, "training point status"
            )
            if status in NON_EXECUTED_TRAINING_STATUSES and point.get("prior_attempt") is None:
                sanitized_points.append({"status": status})
                continue
            timing, entry_ns, _count = sanitize_attempt_timing(
                point, label=f"training {route_id} wall_duration_ns"
            )
            entries_sum += entry_ns
            sanitized_points.append({"status": status, **timing})
        sanitized_routes.append({"route_id": route_id, "points": sanitized_points})
    if summary_wall < entries_sum:
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS",
            "training_run summary wall_duration_ns is smaller than the sum of its point durations",
        )
    return sanitized_routes


def sanitize_run_duration_summary(summary: JsonObject) -> JsonObject:
    """Project one run_routes or training_run summary to a strictly path-free duration receipt."""
    kind = require_string(summary.get("kind"), "run summary kind")
    if kind not in {"run_routes", "training_run"}:
        raise BenchmarkError("BENCH_RUN_DURATIONS", f"unsupported run summary kind: {kind!r}")
    if summary.get("dry_run") is not False:
        raise BenchmarkError(
            "BENCH_RUN_DURATIONS", f"{kind} dry-run summaries have no recorded elapsed durations"
        )
    wall_duration_ns = require_integer(
        summary.get("wall_duration_ns"), 1, _MAX_WALL_NS, f"{kind} wall_duration_ns"
    )
    sanitized: JsonObject = {}
    if kind == "run_routes" and summary.get("schema") is not None:
        if summary["schema"] != _ROUTE_SUMMARY_SCHEMA:
            raise BenchmarkError(
                "BENCH_RUN_DURATIONS", f"unsupported run_routes schema: {summary['schema']!r}"
            )
        sanitized["schema"] = _ROUTE_SUMMARY_SCHEMA
    sanitized["kind"] = kind
    if summary.get("run_id") is not None:
        sanitized["run_id"] = _require_path_free_token(summary["run_id"], "run_id")
    if summary.get("source_commit") is not None:
        commit = require_string(summary["source_commit"], "source_commit")
        if HEX_OBJECT_ID_PATTERN.fullmatch(commit) is None:
            raise BenchmarkError("BENCH_RUN_DURATIONS", "source_commit must be a lowercase hex id")
        sanitized["source_commit"] = commit
    sanitized["dry_run"] = False
    try:
        span = validated_summary_utc_span(summary, wall_duration_ns)
        if span is not None:
            sanitized["started_at_utc"] = require_string(
                summary["started_at_utc"], "started_at_utc"
            )
            sanitized["finished_at_utc"] = require_string(
                summary["finished_at_utc"], "finished_at_utc"
            )
        sanitized["wall_duration_ns"] = wall_duration_ns
        sanitized["routes"] = (
            _sanitize_route_entries(summary, wall_duration_ns)
            if kind == "run_routes"
            else _sanitize_training_routes(summary, wall_duration_ns)
        )
    except ValueError as error:
        raise BenchmarkError("BENCH_RUN_DURATIONS", str(error)) from error
    return sanitized


def _write_sanitized_once(output_dir: Path, filename: str, payload: bytes) -> Path:
    target = output_dir.absolute() / filename
    parent = open_authenticated_directory(target.parent)
    try:
        write_checksum_file_at(
            parent,
            target.name,
            payload,
            ChecksumFileSpec(MAXIMUM_JSON_BYTES, "BENCH_RUN_DURATIONS", "run duration"),
            create_error_code="BENCH_FILE_CREATE",
        )
    finally:
        os.close(parent)
    return target


def export_run_duration_summaries(
    root: Path,
    summary_paths: Sequence[Path],
    output_directory: Path,
) -> JsonObject:
    """Export path-free canonical run-duration JSON receipts into output_directory."""
    if not summary_paths:
        raise BenchmarkError("BENCH_RUN_DURATIONS", "at least one --summary path is required")
    resolved_root = root.resolve(strict=True)
    target_dir = output_directory.absolute()
    if target_dir.is_relative_to(resolved_root) or (
        target_dir.exists() and target_dir.resolve(strict=True).is_relative_to(resolved_root)
    ):
        raise BenchmarkError(
            "BENCH_EXPORT_LOCATION",
            "exported run durations must be outside the repository checkout",
        )
    seen_digests: set[str] = set()
    seen_run_ids: dict[tuple[str, str], str] = {}
    to_write: list[tuple[str, bytes, JsonObject]] = []
    for path in summary_paths:
        raw = read_regular_file(path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
        sanitized = sanitize_run_duration_summary(parse_canonical_run_summary_bytes(raw))
        payload = canonical_json_bytes(sanitized)
        digest = sha256_bytes(payload)
        kind = str(sanitized["kind"])
        raw_run_id = sanitized.get("run_id")
        if isinstance(raw_run_id, str) and raw_run_id:
            prior = seen_run_ids.get((kind, raw_run_id))
            if prior is not None:
                if prior != digest:
                    raise BenchmarkError(
                        "BENCH_RUN_DURATIONS",
                        f"conflicting {kind} summaries share run_id {raw_run_id!r}",
                    )
                continue
            seen_run_ids[(kind, raw_run_id)] = digest
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        to_write.append((digest, payload, sanitized))

    exported_records: list[JsonValue] = []
    for digest, payload, sanitized in to_write:
        written = _write_sanitized_once(target_dir, f"{digest}.json", payload)
        exported_records.append(
            {
                "output_path": str(written),
                "sha256": digest,
                "byte_count": len(payload),
                "kind": sanitized["kind"],
                "source_commit": sanitized.get("source_commit"),
            }
        )
    return {
        "schema": RUN_DURATIONS_EXPORT_SCHEMA,
        "output_directory": str(target_dir),
        "exported_count": len(exported_records),
        "exported": exported_records,
        "publication_eligible": False,
    }


def _run_export_command(arguments: argparse.Namespace, root: Path, _store: FileStore) -> JsonObject:
    return export_run_duration_summaries(root, arguments.summary, arguments.output_directory)


def register_run_duration_export_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    parser = commands.add_parser(
        "export-run-durations",
        help=(
            "export strictly path-free canonical run-duration JSON receipts from run_routes "
            "and training_run summaries into a results checkout run-durations directory. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument(
        "--summary",
        action="append",
        required=True,
        type=Path,
        help="canonical run_routes or training_run summary JSON (repeatable)",
    )
    parser.add_argument(
        "--output-directory",
        required=True,
        type=Path,
        help="existing directory outside the repository checkout for <sha256>.json receipts",
    )
    finish(parser, "export-run-durations", _run_export_command)


__all__ = [
    "EXECUTED_TRAINING_STATUSES",
    "NON_EXECUTED_TRAINING_STATUSES",
    "RUN_DURATIONS_EXPORT_SCHEMA",
    "RUN_ROUTES_STATUSES",
    "TRAINING_POINT_STATUSES",
    "export_run_duration_summaries",
    "parse_canonical_run_summary_bytes",
    "register_run_duration_export_command",
    "sanitize_attempt_timing",
    "sanitize_run_duration_summary",
    "validated_summary_utc_span",
]
