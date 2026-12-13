"""Map verified runner summary retry entries into privacy-safe public prior-attempt metadata."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from ...jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ...machine.measurement_fitness import format_machine_state_check_causes
from ...results.point_retries import (
    RETRY_TRIGGER_CRASH,
    RETRY_TRIGGER_FAILED_SETUP,
    RETRY_TRIGGER_HANG_LIMIT,
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    RETRY_TRIGGER_NOT_STEADY,
    RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
    RETRY_TRIGGERS,
    crash_signal_number,
)
from ...training_timing import ADMITTED, NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity
from ...training_timing.forward_skip import (
    FORWARD_SKIP_FILE_PREFIX,
    ForwardSkipIdentity,
    forward_skip_filename,
    public_forward_comparison_from_record,
    public_forward_evidence_from_record,
    verify_persisted_forward_skip,
)
from ...training_timing.route_stops import (
    ROUTE_RUN_SCHEMA,
    ROUTE_STOP_DIRECTORY,
    route_run_filename,
)
from .routes import PublicResultRoute, registered_profile_paths

_SECOND_ATTEMPT = 2
_EXIT_STATUS_ERROR_CODES = frozenset(
    {
        "BENCH_ENGINE_EXIT",
        "BENCH_SESSION_EOF",
        "BENCH_SESSION_IO",
        "BENCH_SESSION_ENGINE_EXIT",
    }
)


class PriorAttemptLookup(NamedTuple):
    """Target identity and exported bundle for matching a runner summary retry entry."""

    operation: str
    route: PublicResultRoute
    profile_id: str
    bundle: Path | None
    state_root: Path | None = None


class RunSummaryMetadata(NamedTuple):
    """Verified public retry and forward-comparison metadata from one runner summary."""

    prior_attempt: JsonObject | None
    forward_evidence: JsonObject | None = None
    forward_comparison: JsonObject | None = None


_ERROR_CODE_CAUSES: Mapping[str, str] = {
    "BENCH_ENGINE_EXIT": "engine exited before completing work",
    "BENCH_WORKER_CRASH": "measurement worker crashed",
    "BENCH_WORKER_EXIT": "measurement worker exited unexpectedly",
    "BENCH_WORKER_IO": "measurement worker communication failed",
    "BENCH_WORKER_PROTOCOL": "measurement worker protocol error",
    "BENCH_SESSION_ENGINE_EXIT": "engine exited during session",
    "BENCH_SESSION_EOF": "engine closed session output before acknowledgement",
    "BENCH_SESSION_IO": "session pipe closed unexpectedly",
    "BENCH_SESSION_FRAME": "session framing error",
    "BENCH_SESSION_PROTOCOL": "session protocol error",
    "BENCH_SESSION_COMPLETION": "session did not complete cleanly",
    "BENCH_ENGINE_OUTPUT": "engine output exceeded capture limit",
    "BENCH_RESULTS_EMPTY": "measured run produced no result bundle",
    "BENCH_ENGINE_LAUNCH": "engine failed to launch",
    "BENCH_ENGINE_BUILD": "engine build failed",
    "BENCH_MEAS_BUILD": "measurement build failed",
    "BENCH_WORKER_START": "measurement worker failed to start",
    "BENCH_SESSION_OPEN": "session failed to open",
    "BENCH_COMPILE_CACHE": "compile cache setup failed",
    "BENCH_TUNING_FILL": "tuning setup failed",
    "BENCH_TUNING_FILL_EMPTY": "tuning setup produced no cache entry",
    "BENCH_TUNING_FILL_INCOMPLETE": "tuning setup did not complete",
    "BENCH_FITNESS_DEVICE": "device fitness setup failed",
    "BENCH_ROUTE_ENVIRONMENT": "route environment setup failed",
    "BENCH_ROUTE_INPUT": "route input preparation failed",
    "BENCH_ENGINE_EXECUTABLE": "engine executable was not ready",
    "BENCH_WORK_DIRECTORY": "work directory setup failed",
    "BENCH_SESSION_TIMEOUT": "command reached the hang timeout",
    "BENCH_ENGINE_TIMEOUT": "engine transaction reached the hang timeout",
    "BENCH_WORKER_TIMEOUT": "measurement worker reached the hang timeout",
    "BENCH_SESSION_CLEANUP_TIMEOUT": "engine cleanup reached the hang timeout",
    "BENCH_MACHINE_BUSY": "machine was busy",
    "BENCH_MEASUREMENT_LOCK": "shared execution lock was held by another owner",
    "BENCH_MEAS_FITNESS": "machine state check failed",
}

_TRIGGER_FALLBACK_CAUSES: Mapping[str, str] = {
    RETRY_TRIGGER_NOT_STEADY: "interval spread exceeded the precision limit",
    RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND: "doubling check was outside the allowed band",
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE: "warm-up did not settle",
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED: "machine state check failed",
    RETRY_TRIGGER_CRASH: "engine exited unexpectedly",
    RETRY_TRIGGER_FAILED_SETUP: "engine setup or launch failed",
    RETRY_TRIGGER_HANG_LIMIT: "stopped at the hang limit",
}


def public_prior_attempt_cause(trigger: str, prior: JsonObject) -> str:
    """Project a runner prior_attempt entry into curated, privacy-safe public cause text."""
    if trigger == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED:
        tokens: list[str] = []
        for key in ("reason", "error_message"):
            raw_text = prior.get(key)
            if isinstance(raw_text, str):
                tokens.extend(
                    part.strip() for part in raw_text.replace(",", ";").split(";") if part.strip()
                )
        formatted = format_machine_state_check_causes(tokens)
        if formatted is not None:
            return formatted
    raw_code = prior.get("error_code")
    if isinstance(raw_code, str) and raw_code in _ERROR_CODE_CAUSES:
        raw_exit = prior.get("exit_status")
        if raw_code in _EXIT_STATUS_ERROR_CODES and type(raw_exit) is int:
            signal_number = crash_signal_number(raw_exit)
            if signal_number is not None:
                return f"stopped by signal {signal_number}"
            return f"engine exited with status {raw_exit}"
        return _ERROR_CODE_CAUSES[raw_code]
    if (
        prior.get("status") == "stopped_at_step_safety_limit"
        or prior.get("reason") == "step_safety_limit"
    ):
        return "stopped at the single-step hang limit"
    return _TRIGGER_FALLBACK_CAUSES[trigger]


def public_prior_attempt_from_entry(entry: JsonObject) -> JsonObject | None:
    """Extract validated public prior_attempt metadata from one runner summary entry."""
    if "prior_attempt" not in entry:
        return None
    if entry.get("attempt_number") != _SECOND_ATTEMPT:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "prior_attempt requires attempt_number 2")
    trigger = require_string(entry.get("retry_trigger"), "retry_trigger")
    if trigger not in RETRY_TRIGGERS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown runner summary retry_trigger")
    prior = require_object(entry["prior_attempt"], "runner prior_attempt")
    if prior.get("attempt_number") != 1:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "prior_attempt must record attempt 1")
    return {"retry_trigger": trigger, "cause": public_prior_attempt_cause(trigger, prior)}


def _unwrap_summary(summary_path: Path) -> JsonObject:
    raw = read_regular_file(summary_path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
    # write_store_summary frames canonical JSON with one trailing LF; reject extra bytes or LFs.
    stripped = raw[:-1] if raw.endswith(b"\n") and not raw.endswith(b"\n\n") else raw
    if len(stripped) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError("BENCH_JSON_SIZE", "run summary exceeds maximum JSON size")
    document = parse_json_bytes(stripped, "run summary")
    if canonical_json_bytes(document) != stripped:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "run summary must be canonical JSON")
    if document.get("schema") == "kamerton.benchmark-command-envelope/v1":
        return require_object(document.get("data"), "command envelope data")
    return document


def _bundle_matches(
    recorded: object,
    bundle: Path | None,
    *,
    bases: tuple[Path, ...],
) -> bool:
    if bundle is None:
        return recorded is None
    if not isinstance(recorded, str) or not recorded:
        return False
    resolved = bundle.resolve()
    recorded_path = Path(recorded)
    if recorded_path.is_absolute():
        return resolved == recorded_path.resolve()
    return resolved in {(base / recorded_path).resolve() for base in bases}


def _require_forward_workload_profile(summary: JsonObject, root: Path, profile_id: str) -> None:
    raw_profile = summary.get("workload_profile")
    if not isinstance(raw_profile, str) or not raw_profile:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "run_routes summary lacks workload_profile binding"
        )
    registered = registered_profile_paths(root).get(profile_id)
    if registered is None or registered[0] != "forward":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "profile id is not a registered forward profile"
        )
    recorded_path = Path(raw_profile)
    resolved_recorded = (
        recorded_path.resolve() if recorded_path.is_absolute() else (root / recorded_path).resolve()
    )
    if resolved_recorded != registered[1].resolve():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "run_routes summary workload_profile differs from exported profile",
        )


def _find_forward_entry(
    summary: JsonObject, root: Path, route: PublicResultRoute, profile_id: str
) -> JsonObject:
    if summary.get("kind") != "run_routes":
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "forward export requires a run_routes summary")
    _require_forward_workload_profile(summary, root, profile_id)
    matches = [
        row
        for item in require_array(summary["routes"], "summary routes")
        if (row := require_object(item, "summary route")).get("route_id") == route.route_id
        or row.get("plan_id") == route.plan_id
    ]
    if len(matches) != 1:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "run_routes summary does not match one entry for this route"
        )
    return matches[0]


def _find_training_entry(
    summary: JsonObject, route: PublicResultRoute, profile_id: str
) -> JsonObject:
    if summary.get("kind") != "training_run":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training export requires a training_run summary"
        )
    matches: list[JsonObject] = []
    for item in require_array(summary["routes"], "summary routes"):
        route_row = require_object(item, "summary route")
        if route_row.get("route_id") != route.route_id:
            continue
        for pt in require_array(route_row["points"], "route points"):
            pt_row = require_object(pt, "route point")
            if pt_row.get("point_id") == profile_id:
                matches.append(pt_row)
    if len(matches) != 1:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training_run summary does not match one entry for this route and profile",
        )
    return matches[0]


class _VerifiedTrainingRun(NamedTuple):
    store_root: Path
    run_dir: Path
    run_id: str
    index_sha256: str
    plans_ref: JsonObject
    record: JsonObject


def _hashed_point_entry(
    root: Path, run: _VerifiedTrainingRun, lookup: PriorAttemptLookup
) -> JsonObject:
    raw_path = Path(require_string(run.plans_ref.get("path"), "training plans path"))
    index_path = raw_path if raw_path.is_absolute() else root / raw_path
    if index_path.is_symlink() or not index_path.is_file():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary training-plans.json is missing for forward-skip replay",
        )
    index_bytes = read_regular_file(index_path)
    if (
        len(index_bytes) != run.plans_ref.get("byte_count")
        or sha256_bytes(index_bytes) != run.index_sha256
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training-plans.json digest or size differs from verified training run summary",
        )
    index_doc = parse_json_bytes(index_bytes, "training plans")
    for route_item in require_array(index_doc.get("routes"), "training plans routes"):
        route_row = require_object(route_item, "training plans route")
        if route_row.get("route_id") != lookup.route.route_id:
            continue
        for pt_item in require_array(route_row.get("points"), "training plans points"):
            pt_row = require_object(pt_item, "training plans point")
            if pt_row.get("point_id") == lookup.profile_id:
                return pt_row
    raise BenchmarkError(
        "BENCH_PUBLIC_RESULT",
        "training-plans.json lacks the exported point entry",
    )


def _expected_skip_target_from_index(
    indexed_point: JsonObject, expected_plan_id: str, index_sha256: str
) -> tuple[str | None, str]:
    status = indexed_point.get("status")
    if status == ADMITTED:
        plan_ref = require_object(indexed_point.get("plan"), "indexed plan")
        plan_sha = require_string(plan_ref.get("sha256"), "indexed plan sha256")
        return plan_sha, forward_skip_filename(expected_plan_id, plan_sha)
    if status == NOT_ATTEMPTED_AT_THIS_SIZE:
        return None, forward_skip_filename(expected_plan_id, index_sha256)
    raise BenchmarkError(
        "BENCH_PUBLIC_RESULT",
        "training-plans.json point status does not permit a forward skip",
    )


def _verify_training_forward_skip_file(
    root: Path,
    run: _VerifiedTrainingRun,
    lookup: PriorAttemptLookup,
    entry: JsonObject,
) -> JsonObject:
    expected_plan_id = plan_identity(lookup.route.route_id, lookup.profile_id)
    indexed_point = _hashed_point_entry(root, run, lookup)
    expected_plan_sha, expected_name = _expected_skip_target_from_index(
        indexed_point, expected_plan_id, run.index_sha256
    )
    prefix = f"{FORWARD_SKIP_FILE_PREFIX}{expected_plan_id}-"
    candidates = [
        path
        for path in sorted(run.run_dir.iterdir())
        if path.name.startswith(prefix) and path.name.endswith(".json")
    ]
    if (
        len(candidates) != 1
        or candidates[0].name != expected_name
        or candidates[0].is_symlink()
        or not candidates[0].is_file()
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary lacks a verified persisted forward-skip record for this plan",
        )
    skip_record = load_json(candidates[0], "training forward skip", canonical=True)
    expected_condition = require_object(
        indexed_point.get("forward_pass_condition"), "hashed forward_pass_condition"
    )
    verify_persisted_forward_skip(
        root,
        skip_record,
        expected_identity=ForwardSkipIdentity(
            run_id=run.run_id,
            route_id=lookup.route.route_id,
            point_id=lookup.profile_id,
            plan_id=expected_plan_id,
            index_sha256=run.index_sha256,
            plan_sha256=expected_plan_sha,
        ),
        expected_condition=expected_condition,
    )
    if indexed_point.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE and skip_record[
        "forward_evidence"
    ] != indexed_point.get("forward_evidence"):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "persisted staged forward skip differs from training-plans.json",
        )
    if skip_record["forward_evidence"] != entry.get("forward_evidence"):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary forward_evidence differs from persisted store record",
        )
    return public_forward_evidence_from_record(
        require_object(skip_record["forward_evidence"], "forward_evidence")
    )


def _load_verified_training_route_run(
    summary: JsonObject, lookup: PriorAttemptLookup, summary_path: Path
) -> _VerifiedTrainingRun:
    store_root = lookup.state_root
    if store_root is None:
        if (summary_path.parent / ROUTE_STOP_DIRECTORY).is_dir():
            store_root = summary_path.parent
        else:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "training run summary verification requires --state-root with route-run records",
            )
    run_id = require_string(summary.get("run_id"), "training summary run_id")
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "training summary run_id must be a leaf name")
    plans = require_object(summary.get("training_plans"), "training summary plans")
    index_sha256 = require_string(plans.get("sha256"), "training plans sha256")
    stops_dir = store_root / ROUTE_STOP_DIRECTORY
    run_dir = stops_dir / run_id
    record_path = run_dir / route_run_filename(lookup.route.route_id)
    if (
        any(path.is_symlink() for path in (stops_dir, run_dir, record_path))
        or not record_path.is_file()
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary does not match any persisted route-run record in this store",
        )
    run_record = load_json(record_path, "training route-run record", canonical=True)
    if (
        run_record.get("schema") != ROUTE_RUN_SCHEMA
        or run_record.get("run_id") != run_id
        or run_record.get("route_id") != lookup.route.route_id
        or run_record.get("index_sha256") != index_sha256
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary identity differs from the store's persisted route-run record",
        )
    return _VerifiedTrainingRun(store_root, run_dir, run_id, index_sha256, plans, run_record)


def _verify_training_store_binding(
    summary: JsonObject,
    root: Path,
    lookup: PriorAttemptLookup,
    entry: JsonObject,
    summary_path: Path,
) -> tuple[JsonObject | None, JsonObject | None]:
    """Prove the training summary matches the persisted store route-run record and bundle."""
    run = _load_verified_training_route_run(summary, lookup, summary_path)
    point_bundles = require_object(run.record.get("point_bundles"), "route run point_bundles")
    recorded = entry.get("result_bundle")
    forward_evidence: JsonObject | None = None
    if lookup.bundle is None:
        if recorded is not None or lookup.profile_id in point_bundles:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "training run summary result_bundle differs from exported bundle",
            )
        if entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE:
            skipped_ids = {
                str(item)
                for item in require_array(
                    run.record.get("forward_skipped_point_ids", []), "forward_skipped_point_ids"
                )
            }
            if lookup.profile_id not in skipped_ids:
                raise BenchmarkError(
                    "BENCH_PUBLIC_RESULT",
                    "training run summary forward skip is not recorded in persisted route-run",
                )
            forward_evidence = _verify_training_forward_skip_file(root, run, lookup, entry)
    elif (
        not isinstance(recorded, str)
        or not recorded
        or point_bundles.get(lookup.profile_id) != recorded
        or not _bundle_matches(recorded, lookup.bundle, bases=(run.store_root,))
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "run summary result_bundle differs from exported bundle"
        )
    forward_comparison = _verify_training_forward_comparison(run.record, lookup.profile_id, entry)
    return forward_evidence, forward_comparison


def _verify_training_forward_comparison(
    run_record: JsonObject, profile_id: str, entry: JsonObject
) -> JsonObject | None:
    raw_entry_comp = entry.get("forward_comparison")
    if not isinstance(raw_entry_comp, dict):
        return None
    raw_store_comps = run_record.get("forward_comparisons")
    if not isinstance(raw_store_comps, dict) or raw_store_comps.get(profile_id) != raw_entry_comp:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "training run summary forward_comparison differs from persisted route-run",
        )
    return public_forward_comparison_from_record(raw_entry_comp)


def resolve_public_run_summary_context(
    summary_path: Path,
    root: Path,
    lookup: PriorAttemptLookup,
) -> RunSummaryMetadata:
    """Resolve and verify retry and forward-comparison metadata for one exported public row."""
    summary = _unwrap_summary(summary_path)
    if lookup.operation == "forward":
        entry = _find_forward_entry(summary, root, lookup.route, lookup.profile_id)
        if not _bundle_matches(
            entry.get("result_bundle"),
            lookup.bundle,
            bases=(root, summary_path.parent),
        ):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "run summary result_bundle differs from exported bundle"
            )
        return RunSummaryMetadata(public_prior_attempt_from_entry(entry))
    entry = _find_training_entry(summary, lookup.route, lookup.profile_id)
    forward_evidence, forward_comparison = _verify_training_store_binding(
        summary, root, lookup, entry, summary_path
    )
    return RunSummaryMetadata(
        prior_attempt=public_prior_attempt_from_entry(entry),
        forward_evidence=forward_evidence,
        forward_comparison=forward_comparison,
    )


def resolve_public_prior_attempt(
    summary_path: Path,
    root: Path,
    lookup: PriorAttemptLookup,
) -> JsonObject | None:
    """Resolve and verify runner retry metadata for one exported public result row."""
    return resolve_public_run_summary_context(summary_path, root, lookup).prior_attempt


__all__ = [
    "PriorAttemptLookup",
    "RunSummaryMetadata",
    "public_prior_attempt_cause",
    "public_prior_attempt_from_entry",
    "resolve_public_prior_attempt",
    "resolve_public_run_summary_context",
]
