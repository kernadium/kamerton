"""Durable source- and plan-bound campaign state persistence and attempt lifecycle helpers."""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..hardware_limits.campaign_probe_state import atomic_write_canonical_json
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
from ..runtime.git_runner import HEX_OBJECT_ID_PATTERN, BenchmarkSourceError, open_git_runner
from ..storage.store import FileStore
from .selection import discover_all_benchmark_routes
from .stage_common import report_file_sha256, utc_now

CAMPAIGN_STATE_SCHEMA = "kamerton.benchmark-campaign-state/v1"
CAMPAIGN_STATE_FILENAME = "campaign-state.json"

STAGE_FORWARD_B1 = "forward_b1"
STAGE_FORWARD_B16K = "forward_b16k"
STAGE_TRAIN_B16K = "train_b16k"
STAGE_ORDER: tuple[str, ...] = (STAGE_FORWARD_B1, STAGE_FORWARD_B16K, STAGE_TRAIN_B16K)
CANARY_ANSWER_NEEDED = "canary_answer_needed"
CANARY_RECHECK_NEEDED = "canary_recheck_needed"

PLAN_FINGERPRINT_FILES: tuple[str, ...] = (
    "benchmarks/benchmark-definition.json",
    "spec/decisions/MEAS-001.json",
    "spec/decisions/SCEN-001.json",
    "spec/engines.json",
    "benchmarks/profiles/network-2-batch1.json",
    "benchmarks/profiles/network-2-batch16384.json",
    "benchmarks/forward-session-settings.json",
    "benchmarks/route-names.json",
    "benchmarks/tuning-choice-roots.json",
)
_OPTIONAL_FINGERPRINT_FILES: tuple[str, ...] = (
    "benchmarks/profiles/training-network-2-batch16384-adamw32.json",
)


@dataclass(frozen=True, slots=True)
class CampaignStateHandle:
    """Mutable campaign state document paired with its canonical on-disk path."""

    state: JsonObject
    path: Path


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    """Completed logical attempt 1 or 2 payload ready to persist."""

    attempt_number: int
    attempt_record: JsonObject
    retry_trigger: str | None


@dataclass(frozen=True, slots=True)
class StageRuntime:
    """Shared execution runtime passed into forward and training benchmark stages."""

    root: Path
    store: FileStore
    handle: CampaignStateHandle
    stopped: Callable[[], bool] = lambda: False


def require_source_binding(root: Path) -> tuple[str, str]:
    """Return concrete verified (HEAD commit SHA, HEAD tree SHA), failing closed outside Git."""
    try:
        runner = open_git_runner(root)
        commit = (
            runner.execute("rev-parse", "--verify", "--end-of-options", "HEAD^{commit}")
            .strip()
            .decode("ascii")
        )
        tree = (
            runner.execute("rev-parse", "--verify", "--end-of-options", "HEAD^{tree}")
            .strip()
            .decode("ascii")
        )
    except (BenchmarkSourceError, UnicodeDecodeError) as error:
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            "run-benchmark requires a verifiable Git checkout with HEAD commit and tree",
        ) from error
    if (
        HEX_OBJECT_ID_PATTERN.fullmatch(commit) is None
        or HEX_OBJECT_ID_PATTERN.fullmatch(tree) is None
    ):
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            "run-benchmark requires valid lowercase hex Git commit and tree object IDs",
        )
    return commit, tree


def require_clean_tracked_tree(root: Path) -> None:
    """Refuse uncommitted tracked modifications while ignoring generated/untracked files."""
    try:
        runner = open_git_runner(root)
        status_bytes = runner.execute("status", "--porcelain", "--untracked-files=no")
    except BenchmarkSourceError as error:
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            "unable to verify tracked repository cleanliness",
        ) from error
    if status_bytes.strip():
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            "repository has uncommitted tracked changes; refusing to run or resume with "
            "modified tracked files",
        )


def compute_plan_fingerprint(root: Path) -> str:
    """Compute a canonical SHA-256 fingerprint over policy, profile, and route template files."""
    resolved_root = root.resolve(strict=True)
    digests: dict[str, JsonValue] = {}
    for relative in PLAN_FINGERPRINT_FILES:
        path = resolved_root / relative
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError(
                "BENCH_CAMPAIGN_STATE",
                f"required benchmark definition file is missing: {relative}",
            )
        digests[relative] = sha256_bytes(read_regular_file(path))
    for relative in _OPTIONAL_FINGERPRINT_FILES:
        path = resolved_root / relative
        if path.is_file() and not path.is_symlink():
            digests[relative] = sha256_bytes(read_regular_file(path))
    for descriptor in discover_all_benchmark_routes(resolved_root):
        rel = descriptor.template_path.as_posix()
        path = resolved_root / descriptor.template_path
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError(
                "BENCH_CAMPAIGN_STATE",
                f"registered route template is missing: {rel}",
            )
        digests[rel] = sha256_bytes(read_regular_file(path))
    return sha256_bytes(canonical_json_bytes(digests))


def save_campaign_state(state_path: Path, state: JsonObject) -> str:
    """Atomically persist campaign-state.json via temp file + fsync + replace."""
    return atomic_write_canonical_json(state_path, state)


def load_or_init_campaign_state(root: Path, state_path: Path) -> tuple[CampaignStateHandle, bool]:
    """Load and bind campaign-state.json to concrete HEAD commit, tree, and plan fingerprint."""
    source_commit, source_tree = require_source_binding(root)
    plan_fingerprint = compute_plan_fingerprint(root)
    if not state_path.exists():
        require_clean_tracked_tree(root)
        state: JsonObject = {
            "schema": CAMPAIGN_STATE_SCHEMA,
            "source_commit": source_commit,
            "source_tree": source_tree,
            "plan_fingerprint": plan_fingerprint,
            "batch1_answer_generated": False,
            "batch1_canary_recheck_done": False,
            "batch1_canary_verified": False,
            "batch1_canary_route_id": None,
            "batch1_answer_record": None,
            "probe_selection_path": None,
            "gpu_memory_probe_path": None,
            "training_plans": {},
            "stages": {stage: {"invocations": 0, "routes": {}} for stage in STAGE_ORDER},
        }
        save_campaign_state(state_path, state)
        return CampaignStateHandle(state=state, path=state_path), False
    loaded = load_json(state_path, "campaign state", canonical=True)
    if loaded.get("schema") != CAMPAIGN_STATE_SCHEMA:
        raise BenchmarkError("BENCH_CAMPAIGN_STATE", "unsupported campaign state schema")
    for field_name, current in (
        ("source_commit", source_commit),
        ("source_tree", source_tree),
        ("plan_fingerprint", plan_fingerprint),
    ):
        if loaded.get(field_name) != current:
            raise BenchmarkError(
                "BENCH_CAMPAIGN_STATE",
                f"campaign state {field_name} differs from current checkout; "
                "refusing to resume across changed code or benchmark definitions",
            )
    require_clean_tracked_tree(root)
    require_object(loaded.get("training_plans"), "campaign training_plans")
    stages = require_object(loaded.get("stages"), "campaign stages")
    for stage_id in STAGE_ORDER:
        stage_obj = require_object(stages.get(stage_id), f"campaign stage {stage_id}")
        require_object(stage_obj.get("routes"), f"campaign stage {stage_id} routes")
    return CampaignStateHandle(state=loaded, path=state_path), True


def stage_routes(state: JsonObject, stage_id: str) -> JsonObject:
    """Return the mutable route map for one stage inside campaign state."""
    stages = require_object(state["stages"], "campaign stages")
    stage = require_object(stages[stage_id], f"stage {stage_id}")
    return require_object(stage["routes"], f"stage {stage_id} routes")


def get_or_create_route_record(state: JsonObject, stage_id: str, route_id: str) -> JsonObject:
    """Fetch or initialize a per-route tracking object inside one stage."""
    routes = stage_routes(state, stage_id)
    if route_id not in routes:
        routes[route_id] = {
            "route_id": route_id,
            "status": "pending",
            "attempt_1": None,
            "attempt_2": None,
            "interrupted_attempts": [],
            "final_outcome": None,
        }
    return require_object(routes[route_id], f"{stage_id}:{route_id}")


def mark_attempt_running(
    handle: CampaignStateHandle,
    target: tuple[str, str, int],
    plan_binding: tuple[str, str | None],
    *,
    canary_recheck: bool = False,
) -> str:
    """Atomically record a campaign-owned attempt identity before invoking any runner."""
    stage_id, route_id, attempt_number = target
    expected_plan_id, plan_sha256 = plan_binding
    run_request_id = f"campaign-{stage_id}-{route_id}-a{attempt_number}-{secrets.token_hex(6)}"
    record = get_or_create_route_record(handle.state, stage_id, route_id)
    record.pop("pending_attempt_number", None)
    record["status"] = "running"
    record["active_attempt"] = {
        "attempt_number": attempt_number,
        "stage_id": stage_id,
        "route_id": route_id,
        "plan_id": expected_plan_id,
        "plan_sha256": plan_sha256,
        "run_request_id": run_request_id,
        "job_id": None,
        "attempt_id": None,
        "started_at_utc": utc_now(),
        **({"canary_recheck": True} if canary_recheck else {}),
    }
    save_campaign_state(handle.path, handle.state)
    return run_request_id


def bind_running_attempt(
    handle: CampaignStateHandle,
    point: tuple[str, str],
    binding: tuple[str, str, str, str],
) -> None:
    """Persist concrete (job_id, attempt_id, plan_id, plan_sha256) before engine launch."""
    stage_id, route_id = point
    job_id, attempt_id, plan_id, plan_sha256 = binding
    record = get_or_create_route_record(handle.state, stage_id, route_id)
    active = require_object(record.get("active_attempt"), f"{stage_id}:{route_id} active_attempt")
    expected_plan_id = active.get("plan_id")
    if isinstance(expected_plan_id, str) and expected_plan_id and expected_plan_id != plan_id:
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            f"dispatched plan_id {plan_id!r} differs from expected {expected_plan_id!r}",
        )
    active["job_id"] = job_id
    active["attempt_id"] = attempt_id
    active["plan_id"] = plan_id
    active["plan_sha256"] = plan_sha256
    save_campaign_state(handle.path, handle.state)


def record_canary_bootstrap_pending(
    handle: CampaignStateHandle,
    route_id: str,
    entry: JsonObject,
    *,
    bundle_roots: tuple[Path, Path] | None = None,
) -> None:
    """Persist a cold batch-1 canary as answer/recheck needed separately from terminal failure."""
    record = get_or_create_route_record(handle.state, STAGE_FORWARD_B1, route_id)
    record.pop("active_attempt", None)
    record.pop("pending_attempt_number", None)
    entry_copy = dict(entry)
    if bundle_roots is not None:
        raw_bundle = entry_copy.get("result_bundle")
        if isinstance(raw_bundle, str) and raw_bundle:
            entry_copy["report_sha256"] = report_file_sha256(
                bundle_roots[0], bundle_roots[1], raw_bundle
            )
    record["canary_bootstrap_entry"] = entry_copy
    record["final_outcome"] = None
    record["status"] = (
        CANARY_RECHECK_NEEDED
        if handle.state.get("batch1_answer_generated") is True
        else CANARY_ANSWER_NEEDED
    )
    handle.state["batch1_canary_route_id"] = route_id
    save_campaign_state(handle.path, handle.state)


def record_operator_interruption(
    handle: CampaignStateHandle,
    stage_id: str,
    route_id: str,
    attempt_number: int,
) -> None:
    """Persist an operator SIGINT/SIGTERM stop visibly without consuming a retry slot."""
    record = get_or_create_route_record(handle.state, stage_id, route_id)
    active = record.pop("active_attempt", None)
    started = active.get("started_at_utc") if isinstance(active, dict) else None
    is_canary_bootstrap = (
        stage_id == STAGE_FORWARD_B1
        and attempt_number == 1
        and handle.state.get("batch1_canary_recheck_done") is not True
        and isinstance(record.get("canary_bootstrap_entry"), dict)
    )
    interrupted = cast(list[JsonValue], record.setdefault("interrupted_attempts", []))
    interrupted.append(
        {
            "attempt_number": attempt_number,
            "reason": "operator_stop",
            "started_at_utc": started,
            "detected_at_utc": utc_now(),
        }
    )
    if is_canary_bootstrap:
        record.pop("pending_attempt_number", None)
        record["status"] = (
            CANARY_RECHECK_NEEDED
            if handle.state.get("batch1_answer_generated") is True
            else CANARY_ANSWER_NEEDED
        )
    else:
        record["status"] = "interrupted_pending"
        record["pending_attempt_number"] = attempt_number
    save_campaign_state(handle.path, handle.state)


def record_attempt_result(
    handle: CampaignStateHandle,
    stage_id: str,
    route_id: str,
    outcome: AttemptOutcome,
    *,
    bundle_roots: tuple[Path, Path] | None = None,
) -> None:
    """Atomically record a completed attempt 1 or 2 and finalize when no retry applies."""
    record = get_or_create_route_record(handle.state, stage_id, route_id)
    record.pop("active_attempt", None)
    record.pop("pending_attempt_number", None)
    attempt_copy = dict(outcome.attempt_record)
    if bundle_roots is not None:
        raw_bundle = attempt_copy.get("result_bundle")
        if isinstance(raw_bundle, str) and raw_bundle:
            attempt_copy["report_sha256"] = report_file_sha256(
                bundle_roots[0], bundle_roots[1], raw_bundle
            )
    key = "attempt_1" if outcome.attempt_number == 1 else "attempt_2"
    record[key] = attempt_copy
    if outcome.attempt_number == 1 and outcome.retry_trigger is not None:
        record["status"] = "awaiting_retry"
        record["retry_trigger"] = outcome.retry_trigger
        record["final_outcome"] = None
    else:
        record["status"] = "finished"
        record["final_outcome"] = {
            "status": attempt_copy.get("status"),
            "authoritative_attempt": outcome.attempt_number,
        }
    save_campaign_state(handle.path, handle.state)


def is_pass1_complete(record: JsonObject) -> bool:
    """True when the first attempt has already finished (succeeded, failed, or Clause 4b skip)."""
    return record.get("attempt_1") is not None or record.get("final_outcome") is not None


def needs_pass2_retry(record: JsonObject) -> str | None:
    """Return retry trigger when the deferred second attempt is due and has not finished."""
    if record.get("attempt_2") is not None or record.get("final_outcome") is not None:
        return None
    trigger = record.get("retry_trigger")
    if record.get("attempt_1") is not None and isinstance(trigger, str) and trigger:
        return trigger
    return None


__all__ = [
    "CAMPAIGN_STATE_FILENAME",
    "CAMPAIGN_STATE_SCHEMA",
    "CANARY_ANSWER_NEEDED",
    "CANARY_RECHECK_NEEDED",
    "PLAN_FINGERPRINT_FILES",
    "STAGE_FORWARD_B1",
    "STAGE_FORWARD_B16K",
    "STAGE_ORDER",
    "STAGE_TRAIN_B16K",
    "AttemptOutcome",
    "CampaignStateHandle",
    "StageRuntime",
    "bind_running_attempt",
    "compute_plan_fingerprint",
    "get_or_create_route_record",
    "is_pass1_complete",
    "load_or_init_campaign_state",
    "mark_attempt_running",
    "needs_pass2_retry",
    "record_attempt_result",
    "record_canary_bootstrap_pending",
    "record_operator_interruption",
    "require_clean_tracked_tree",
    "require_source_binding",
    "save_campaign_state",
    "stage_routes",
]
