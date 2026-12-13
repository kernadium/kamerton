"""Shared bundle resolution, stage timing, and state projection helpers for campaign stages."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_object,
    sha256_bytes,
)
from ..training_timing.runner_support import fresh_run_id


def count_probe_attempts(probe_state_path: Path) -> int:
    """Count cumulative recorded probe rung attempts in probes-state.json."""
    if not probe_state_path.is_file():
        return 0
    doc = load_json(probe_state_path, "probe state", canonical=True)
    rungs = require_object(doc.get("rungs", {}), "rungs")
    total = 0
    for rec in rungs.values():
        if isinstance(rec, dict):
            raw_attempts = rec.get("attempts")
            if type(raw_attempts) is int:
                total += raw_attempts
    return total


def utc_now() -> str:
    """Return the current UTC timestamp in canonical ISO-8601 Z spelling."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def ensure_stage_run_id(stage_obj: JsonObject, stage_id: str) -> tuple[str, bool]:
    """Return (run_id, created) for a persistent path-free run identifier unique to one stage."""
    raw = stage_obj.get("run_id")
    if isinstance(raw, str) and raw:
        return raw, False
    run_id = f"{stage_id}-{fresh_run_id()}"
    stage_obj["run_id"] = run_id
    return run_id, True


def format_bundle_path(root: Path, resolved_store: Path, bundle_rel: str) -> tuple[str, str]:
    """Format (state_directory, result_bundle) cleanly for both in-repo and external stores."""
    if resolved_store.is_relative_to(root):
        state_text = resolved_store.relative_to(root).as_posix()
        bundle_text = (resolved_store / bundle_rel).relative_to(root).as_posix()
        return state_text, bundle_text
    return str(resolved_store), bundle_rel


def resolve_bundle_dir(root: Path, resolved_store: Path, bundle_text: str | None) -> Path | None:
    """Resolve a recorded result_bundle path relative to either repository root or state root."""
    if not isinstance(bundle_text, str) or not bundle_text:
        return None
    candidate = Path(bundle_text)
    if candidate.is_absolute():
        return candidate if candidate.is_dir() else None
    for base in (root, resolved_store):
        resolved = base / candidate
        if resolved.is_dir():
            return resolved
    return None


def report_file_sha256(root: Path, resolved_store: Path, bundle_text: str | None) -> str | None:
    """Return SHA-256 of report.json inside a recorded bundle dir, or None if no bundle path."""
    if not isinstance(bundle_text, str) or not bundle_text:
        return None
    bundle_dir = resolve_bundle_dir(root, resolved_store, bundle_text)
    if bundle_dir is None or bundle_dir.is_symlink():
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE", f"recorded result bundle directory is missing: {bundle_text}"
        )
    report_path = bundle_dir / "report.json"
    if report_path.is_symlink() or not report_path.is_file():
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE", f"recorded result bundle lacks report.json: {bundle_text}"
        )
    return sha256_bytes(read_regular_file(report_path))


def entry_total_wall_ns(entry: JsonObject) -> int:
    """Return total monotonic wall_duration_ns across an entry and its optional prior_attempt."""
    wall = entry.get("wall_duration_ns")
    total = wall if type(wall) is int and wall > 0 else 1
    prior = entry.get("prior_attempt")
    if isinstance(prior, dict):
        prior_wall = prior.get("wall_duration_ns")
        if type(prior_wall) is int and prior_wall > 0:
            total += prior_wall
    return total


def stage_summary_state_digest(stage_obj: JsonObject) -> str:
    """Hash a stage's recorded route outcomes and run_id so stale summaries are rebuilt."""
    routes = require_object(stage_obj.get("routes", {}), "stage routes")
    projected_routes: JsonObject = {}
    for route_id in sorted(routes):
        rec = require_object(routes[route_id], route_id)
        projected_routes[route_id] = {
            "attempt_1": rec.get("attempt_1"),
            "attempt_2": rec.get("attempt_2"),
            "clause_4b_skip_entry": rec.get("clause_4b_skip_entry"),
            "retry_trigger": rec.get("retry_trigger"),
            "final_outcome": rec.get("final_outcome"),
        }
    payload: JsonObject = {"run_id": stage_obj.get("run_id"), "routes": projected_routes}
    return sha256_bytes(canonical_json_bytes(payload))


def summary_matches_journal(stage_obj: JsonObject, summary_path: Path) -> bool:
    """Return True iff summary_path exists and matches the current journal state & digest."""
    if summary_path.is_symlink() or not summary_path.is_file():
        return False
    expected_state_sha = stage_obj.get("summary_state_sha256")
    expected_file_sha = stage_obj.get("summary_sha256")
    if not isinstance(expected_state_sha, str) or not isinstance(expected_file_sha, str):
        return False
    if expected_state_sha != stage_summary_state_digest(stage_obj):
        return False
    return sha256_bytes(read_regular_file(summary_path)) == expected_file_sha


def record_written_summary(stage_obj: JsonObject, summary_path: Path) -> None:
    """Bind stage journal state digest and written summary bytes digest after atomic write."""
    stage_obj["summary_state_sha256"] = stage_summary_state_digest(stage_obj)
    stage_obj["summary_sha256"] = sha256_bytes(read_regular_file(summary_path))


def stage_summary_timing(
    entries_sum: int,
    started: tuple[str, int],
    *,
    single_invocation: bool,
    prior_wall_ns: int = 0,
    executed: int = 1,
) -> tuple[int, str | None, str | None]:
    """Compute (wall_duration_ns, started_at_utc, finished_at_utc) preserving prior wall time."""
    started_utc, started_ns = started
    if single_invocation:
        elapsed_ns = max(1, time.perf_counter_ns() - started_ns)
        return max(entries_sum, elapsed_ns), started_utc, utc_now()
    if executed > 0:
        elapsed_ns = max(1, time.perf_counter_ns() - started_ns)
        accumulated = prior_wall_ns + elapsed_ns if prior_wall_ns > 0 else entries_sum
    else:
        accumulated = prior_wall_ns
    return max(1, entries_sum, accumulated), None, None


def verify_cached_stage_bundles(
    root: Path, resolved_store: Path, state: JsonObject, stage_order: tuple[str, ...]
) -> None:
    """Verify every recorded result bundle in campaign state still exists and matches its hash."""
    stages = require_object(state["stages"], "campaign stages")
    for stage_id in stage_order:
        routes = require_object(
            require_object(stages[stage_id], stage_id)["routes"], f"{stage_id} routes"
        )
        for route_id in sorted(routes):
            record = require_object(routes[route_id], f"{stage_id}:{route_id}")
            for slot_key in ("attempt_1", "attempt_2", "canary_bootstrap_entry"):
                slot = record.get(slot_key)
                if not isinstance(slot, dict):
                    continue
                raw_bundle = slot.get("result_bundle")
                if not isinstance(raw_bundle, str) or not raw_bundle:
                    continue
                actual_sha = report_file_sha256(root, resolved_store, raw_bundle)
                expected_sha = slot.get("report_sha256")
                if isinstance(expected_sha, str) and actual_sha != expected_sha:
                    raise BenchmarkError(
                        "BENCH_CAMPAIGN_STATE",
                        f"recorded report.json digest differs for {stage_id}:{route_id} "
                        f"({slot_key}): {raw_bundle}",
                    )


def project_stage_points(raw_stages: JsonValue, stage_order: tuple[str, ...]) -> JsonObject:
    """Project campaign stage state into compact closed public per-route status records."""
    stages = require_object(raw_stages, "campaign stages")
    projected: JsonObject = {}
    for stage_id in stage_order:
        stage = require_object(stages[stage_id], stage_id)
        raw_routes = require_object(stage["routes"], f"{stage_id} routes")
        routes_out: JsonObject = {}
        for route_id, raw_rec in sorted(raw_routes.items()):
            rec = require_object(raw_rec, route_id)
            final = rec.get("final_outcome")
            final_status = final.get("status") if isinstance(final, dict) else None
            auth_att = final.get("authoritative_attempt") if isinstance(final, dict) else None
            interrupted = rec.get("interrupted_attempts")
            routes_out[route_id] = {
                "route_id": route_id,
                "status": str(rec.get("status", "pending")),
                "retry_trigger": (
                    rec["retry_trigger"] if isinstance(rec.get("retry_trigger"), str) else None
                ),
                "final_status": final_status if isinstance(final_status, str) else None,
                "authoritative_attempt": auth_att if type(auth_att) is int else None,
                "interrupted_count": len(interrupted) if isinstance(interrupted, list) else 0,
            }
        projected[stage_id] = {"invocations": stage.get("invocations", 0), "routes": routes_out}
    return projected


__all__ = [
    "count_probe_attempts",
    "ensure_stage_run_id",
    "entry_total_wall_ns",
    "format_bundle_path",
    "project_stage_points",
    "record_written_summary",
    "report_file_sha256",
    "resolve_bundle_dir",
    "stage_summary_state_digest",
    "stage_summary_timing",
    "summary_matches_journal",
    "utc_now",
    "verify_cached_stage_bundles",
]
