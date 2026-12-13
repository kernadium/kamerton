"""Batch-1 reference-answer bootstrap, strict canary gate, and canonical forward summary writer."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

from ..forward_session.reference_weights import WEIGHTS_DIRECTORY, file_digest
from ..hardware_limits.campaign_probe_state import atomic_write_canonical_json
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from ..route_runner.summary import SummaryContext, attach_prior_route_attempt, build_summary
from ..storage.store import FileStore
from .forward_support import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    AnswerBootstrapFn,
    ForwardStageConfig,
)
from .recovery import expected_point_plan_id
from .selection import CampaignRoute
from .stage_common import (
    entry_total_wall_ns,
    record_written_summary,
    resolve_bundle_dir,
    stage_summary_timing,
)
from .state import (
    CANARY_RECHECK_NEEDED,
    STAGE_FORWARD_B1,
    CampaignStateHandle,
    get_or_create_route_record,
    mark_attempt_running,
    save_campaign_state,
    stage_routes,
)

type BoundForwardExecutor = Callable[[CampaignRoute, int, str], JsonObject]
_SCHEMA_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
_COMMAND_SCHEMA_FILE = "command-envelope.schema.json"
_REFERENCE_ANSWER_COMMAND = "reference-answer"


def is_batch1_canary_checked(entry: JsonObject) -> bool:
    """Return True iff entry satisfies the strict batch-1 canary checked-answer gate."""
    check = entry.get("reference_check")
    return (
        entry.get("status") == "succeeded"
        and entry.get("error_code") is None
        and isinstance(check, dict)
        and check.get("outcome") == "within_tolerance"
        and type(check.get("compared_value_count")) is int
        and check.get("compared_value_count") == 1
        and check.get("retained") is True
    )


def is_cold_missing_answer_entry(
    root: Path, resolved_store: Path, entry: JsonObject
) -> Path | None:
    """Return bundle_dir iff entry is a cold missing-reference-answer result with plan.json."""
    check = entry.get("reference_check")
    if (
        entry.get("error_code") != NO_ANSWER_CODE
        or not isinstance(check, dict)
        or check.get("reason") != NO_ANSWER_REASON
    ):
        return None
    bundle_text = entry.get("result_bundle")
    bundle_dir = resolve_bundle_dir(
        root, resolved_store, bundle_text if isinstance(bundle_text, str) else None
    )
    if bundle_dir is None or not (bundle_dir / "plan.json").is_file():
        return None
    return bundle_dir


def require_batch1_canary_verified(
    handle: CampaignStateHandle, route_id: str, entry: JsonObject
) -> None:
    """Enforce the batch-1 canary gate fail-closed before any subsequent point or stage."""
    handle.state["batch1_canary_route_id"] = route_id
    if is_batch1_canary_checked(entry):
        handle.state["batch1_canary_verified"] = True
        save_campaign_state(handle.path, handle.state)
        return
    handle.state["batch1_canary_verified"] = False
    save_campaign_state(handle.path, handle.state)
    raise BenchmarkError(
        "BENCH_BATCH1_CANARY",
        f"batch-1 canary {route_id!r} failed required checked-answer gate "
        f"(status={entry.get('status')!r}, error_code={entry.get('error_code')!r})",
    )


def _cached_weights_sha256(bundle_dir: Path) -> str | None:
    init_report = bundle_dir / "preparation/outputs/report.json"
    if not init_report.is_file():
        return None
    try:
        report = load_json(init_report, "init report")
        for item in require_array(report.get("outputs", []), "initial outputs"):
            output = require_object(item, "initial output")
            if output.get("name") == "initial_parameters":
                raw_sha = file_digest(output).get("sha256")
                return raw_sha if isinstance(raw_sha, str) else None
    except BenchmarkError:
        return None
    return None


def _envelope_error(envelope: JsonObject) -> BenchmarkError | None:
    if envelope.get("status") != "error":
        return None
    errors = envelope.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        code = errors[0].get("code")
        message = errors[0].get("message")
        if isinstance(code, str) and isinstance(message, str):
            return BenchmarkError(code, message)
    return BenchmarkError("BENCH_REFERENCE_ANSWER", "reference-answer child returned status=error")


def _child_failure(completed: subprocess.CompletedProcess[bytes], reason: str) -> BenchmarkError:
    raw_detail = (completed.stderr or completed.stdout or b"").strip()[-400:]
    detail = raw_detail.decode("utf-8", errors="replace")
    suffix = f": {detail}" if detail else ""
    return BenchmarkError(
        "BENCH_REFERENCE_ANSWER",
        f"reference-answer child {reason} (exit={completed.returncode}){suffix}",
    )


def _parse_reference_answer_envelope(completed: subprocess.CompletedProcess[bytes]) -> JsonObject:
    raw = completed.stdout.strip()
    if not raw:
        raise _child_failure(completed, "produced empty output")
    try:
        envelope = parse_json_bytes(raw, "reference-answer envelope")
        validate_public_document(_SCHEMA_REPOSITORY_ROOT, _COMMAND_SCHEMA_FILE, envelope)
    except BenchmarkError as caught_error:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            f"reference-answer child returned invalid command envelope "
            f"(exit={completed.returncode}): {caught_error}",
        ) from caught_error
    error = _envelope_error(envelope)
    if error is not None:
        if completed.returncode != 0 and envelope.get("command") == _REFERENCE_ANSWER_COMMAND:
            raise error
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            f"reference-answer child returned mismatched error envelope "
            f"(command={envelope.get('command')!r}, exit={completed.returncode}): {error}",
        )
    data = envelope.get("data")
    if (
        completed.returncode != 0
        or envelope.get("status") != "success"
        or envelope.get("command") != _REFERENCE_ANSWER_COMMAND
        or not isinstance(data, dict)
        or data.get("kind") != "reference_answers"
    ):
        raise _child_failure(completed, "returned unexpected command receipt")
    return data


def default_compute_answers(
    root: Path, plan_path: Path, weights_dir: Path, selected: str | None
) -> JsonObject:
    """Compute canonical Batch-1 reference answers in a pinned child process."""
    if weights_dir.name != WEIGHTS_DIRECTORY.name:
        raise BenchmarkError(
            "BENCH_REFERENCE_WEIGHTS",
            f"weights directory must end with {WEIGHTS_DIRECTORY.name!r}: {weights_dir}",
        )
    command = [
        sys.executable,
        "-m",
        "kamerton_benchmark",
        _REFERENCE_ANSWER_COMMAND,
        "--repository-root",
        str(root),
        "--state-root",
        str(weights_dir.parent),
        "--plan",
        str(plan_path),
    ]
    if selected is not None:
        command.extend(("--weights", selected))
    command.append("--json")
    process = importlib.import_module("kamerton_build.process_environment")
    registry = importlib.import_module("kamerton_build.registry")
    try:
        child_env = cast(dict[str, str], process.with_pinned_generation_controls(os.environ, root))
    except registry.BuildError as error:
        raise BenchmarkError("BENCH_REFERENCE_PROFILE", str(error)) from error
    pinned_cpu = importlib.import_module("kamerton_build.pinned_cpu")
    refusal = pinned_cpu.command_refusal(command, child_env)
    if isinstance(refusal, str):
        raise BenchmarkError(
            "BENCH_REFERENCE_PROFILE", f"reference-answer cannot run here: {refusal}"
        )
    completed = subprocess.run(
        command,
        env=child_env,
        capture_output=True,
        check=False,
    )
    return _parse_reference_answer_envelope(completed)


def _bootstrap_and_recheck(
    root: Path,
    store: FileStore,
    handle: CampaignStateHandle,
    canary: tuple[CampaignRoute, JsonObject, Path],
    callbacks: tuple[BoundForwardExecutor, AnswerBootstrapFn, Callable[[], bool]],
) -> tuple[JsonObject, int]:
    canary_route, first_entry, bundle_dir = canary
    executor, compute_fn, stopped = callbacks
    resolved_store = store.root.resolve(strict=True)
    if handle.state.get("batch1_answer_generated") is not True:
        selected_weights = _cached_weights_sha256(bundle_dir)
        try:
            answer_record = compute_fn(
                root,
                bundle_dir / "plan.json",
                resolved_store / WEIGHTS_DIRECTORY,
                selected_weights,
            )
        except KeyboardInterrupt:
            return {"status": "interrupted"}, 0
        handle.state["batch1_answer_generated"] = True
        handle.state["batch1_answer_record"] = answer_record
        record = get_or_create_route_record(handle.state, STAGE_FORWARD_B1, canary_route.route_id)
        record["status"] = CANARY_RECHECK_NEEDED
        save_campaign_state(handle.path, handle.state)
    if stopped():
        return {"status": "interrupted"}, 0
    expected_plan = expected_point_plan_id(STAGE_FORWARD_B1, canary_route)
    run_request_id = mark_attempt_running(
        handle,
        (STAGE_FORWARD_B1, canary_route.route_id, 1),
        (expected_plan, None),
        canary_recheck=True,
    )
    try:
        rechecked = executor(canary_route, 1, run_request_id)
    except KeyboardInterrupt:
        return {"status": "interrupted"}, 0
    if rechecked.get("status") == "interrupted":
        return {"status": "interrupted"}, 0
    handle.state["batch1_canary_recheck_done"] = True
    save_campaign_state(handle.path, handle.state)
    rechecked["bootstrap_initial_attempt"] = {
        "result_bundle": first_entry.get("result_bundle"),
        "error_code": first_entry.get("error_code"),
    }
    return rechecked, 1


def maybe_bootstrap_batch1(
    root: Path,
    store: FileStore,
    handle: CampaignStateHandle,
    canary: tuple[CampaignRoute, JsonObject],
    callbacks: tuple[BoundForwardExecutor, AnswerBootstrapFn, Callable[[], bool]],
) -> tuple[JsonObject, int]:
    """Generate Batch-1 reference answers once on cold state and re-run canary once."""
    canary_route, first_entry = canary
    resolved_store = store.root.resolve(strict=True)
    if is_batch1_canary_checked(first_entry):
        return first_entry, 0
    if handle.state.get("batch1_canary_recheck_done") is True:
        return first_entry, 0
    bundle_dir = is_cold_missing_answer_entry(root, resolved_store, first_entry)
    if bundle_dir is None:
        return first_entry, 0
    return _bootstrap_and_recheck(
        root, store, handle, (canary_route, first_entry, bundle_dir), callbacks
    )


def authoritative_forward_summary_entry(record: JsonObject) -> JsonObject | None:
    """Return authoritative attempt_2 (+ prior_attempt) or attempt_1 for a forward route record."""
    attempt_1, attempt_2 = record.get("attempt_1"), record.get("attempt_2")
    if isinstance(attempt_2, dict) and isinstance(attempt_1, dict):
        trigger = record.get("retry_trigger")
        return attach_prior_route_attempt(
            attempt_2, attempt_1, trigger=trigger if isinstance(trigger, str) else "retry"
        )
    return attempt_1 if isinstance(attempt_1, dict) else None


def write_forward_stage_summary(
    root: Path,
    resolved_store: Path,
    state: JsonObject,
    config: ForwardStageConfig,
    timing: tuple[str, int, bool, int],
) -> Path | None:
    """Write canonical routes-summary JSON bound to exact journal state and file digest."""
    routes_map = stage_routes(state, config.stage_id)
    entries = [
        entry
        for route_id in sorted(routes_map)
        if (
            entry := authoritative_forward_summary_entry(
                require_object(routes_map[route_id], route_id)
            )
        )
        is not None
    ]
    if not entries:
        return None
    started_utc, started_ns, single_invocation, executed = timing
    stage_obj = require_object(
        require_object(state["stages"], "stages")[config.stage_id], config.stage_id
    )
    raw_prior = stage_obj.get("accumulated_wall_ns")
    prior_wall = raw_prior if type(raw_prior) is int and raw_prior > 0 else 0
    entries_sum = sum(entry_total_wall_ns(entry) for entry in entries)
    wall_ns, utc_start, utc_end = stage_summary_timing(
        entries_sum,
        (started_utc, started_ns),
        single_invocation=single_invocation,
        prior_wall_ns=prior_wall,
        executed=executed,
    )
    stage_obj["accumulated_wall_ns"] = wall_ns
    source_commit = state.get("source_commit")
    context = SummaryContext(
        device_filter="all",
        tuning_fill="auto",
        store_path=config.tuning_store,
        workload_profile=config.workload_profile,
        selected_count=len(entries),
        source_commit=source_commit if isinstance(source_commit, str) else None,
    )
    summary, _failed = build_summary(
        context,
        entries,
        wall_duration_ns=wall_ns,
        started_at_utc=utc_start,
        finished_at_utc=utc_end,
    )
    stage_run_id = stage_obj.get("run_id")
    if isinstance(stage_run_id, str) and stage_run_id:
        summary["run_id"] = stage_run_id
    summary_path = resolved_store / config.summary_filename
    summary["summary_path"] = (
        summary_path.relative_to(root).as_posix()
        if summary_path.is_relative_to(root)
        else str(summary_path)
    )
    atomic_write_canonical_json(summary_path, summary)
    record_written_summary(stage_obj, summary_path)
    return summary_path


__all__ = [
    "BoundForwardExecutor",
    "authoritative_forward_summary_entry",
    "default_compute_answers",
    "is_batch1_canary_checked",
    "is_cold_missing_answer_entry",
    "maybe_bootstrap_batch1",
    "require_batch1_canary_verified",
    "write_forward_stage_summary",
]
