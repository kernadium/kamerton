"""Exclusive coordinator locking and campaign-scoped crash-window recovery."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from ..forward_session import plan_identity as forward_plan_identity
from ..forward_session.workload_profile import diagnostic_id
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..models import find_queue_job, queue_attempt_id
from ..storage.queue_authority import claim_descriptor
from ..storage.store import ATTEMPT_SCHEMA, FileStore
from ..training_timing import plan_identity as training_plan_identity
from ..training_timing.runner_support import training_retry_trigger
from .forward_support import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    adopt_forward_entry_from_bundle,
    build_failed_forward_entry_from_attempt,
    classify_forward_retry,
)
from .selection import CampaignRoute
from .stage_common import utc_now
from .state import (
    CANARY_ANSWER_NEEDED,
    CANARY_RECHECK_NEEDED,
    STAGE_FORWARD_B1,
    STAGE_FORWARD_B16K,
    STAGE_ORDER,
    STAGE_TRAIN_B16K,
    AttemptOutcome,
    CampaignStateHandle,
    get_or_create_route_record,
    record_attempt_result,
    record_canary_bootstrap_pending,
    save_campaign_state,
)
from .training_plans import TRAIN_POINT_ID
from .training_support import (
    build_failed_training_entry_from_attempt,
    build_training_entry_from_attempt,
)
from .training_tuning import (
    attach_training_fill_receipt,
    receipt_for_adopted_job,
    relative_receipt_path,
    verify_adopted_training_replay,
)

type AdoptAttemptFn = Callable[
    [str, str, int, JsonObject, Path | None], tuple[JsonObject, str | None]
]

_B1_DIAG_ID = diagnostic_id("network_2", 1)
_B16K_DIAG_ID = diagnostic_id("network_2", 16384)
_COORDINATOR_LOCK_NAME = ".campaign-state.lock"


@contextmanager
def campaign_coordinator_lock(store_root: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking coordinator lock on the state root."""
    resolved = store_root.resolve(strict=True)
    lock_path = resolved / _COORDINATOR_LOCK_NAME
    if lock_path.is_symlink():
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE", f"campaign coordinator lock must not be symlink: {lock_path}"
        )
    descriptor = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    with claim_descriptor(descriptor, "BENCH_RUNNER_ACTIVE"):
        yield


def expected_point_plan_id(stage_id: str, route: CampaignRoute) -> str:
    """Compute the exact FileStore plan_id expected for one (stage_id, route) campaign point."""
    if stage_id == STAGE_FORWARD_B1:
        return forward_plan_identity(route.forward_plan_id, _B1_DIAG_ID)
    if stage_id == STAGE_FORWARD_B16K:
        return forward_plan_identity(route.forward_plan_id, _B16K_DIAG_ID)
    if stage_id == STAGE_TRAIN_B16K:
        return training_plan_identity(route.route_id, TRAIN_POINT_ID)
    raise BenchmarkError("BENCH_CAMPAIGN_STATE", f"unsupported campaign stage: {stage_id!r}")


def _lookup_request_attempt(queue_state: JsonObject, run_request_id: str) -> tuple[str, str] | None:
    for item in require_array(queue_state.get("requests", []), "queue requests"):
        req = require_object(item, "queue request")
        if req.get("operation") != "run" or req.get("client_request_id") != run_request_id:
            continue
        raw_job = req.get("job_id")
        if isinstance(raw_job, str) and raw_job:
            return raw_job, queue_attempt_id(req)
    return None


def _resolve_owned_job_and_attempt(
    store: FileStore,
    active_attempt: JsonObject,
    expected_plan_id: str,
) -> tuple[str, str] | None:
    """Resolve ONLY a campaign-owned (job_id, attempt_id) verified against expected_plan_id."""
    recorded_plan = active_attempt.get("plan_id")
    if isinstance(recorded_plan, str) and recorded_plan and recorded_plan != expected_plan_id:
        return None
    queue_state = store.load_queue()
    raw_job = active_attempt.get("job_id")
    raw_att = active_attempt.get("attempt_id")
    if isinstance(raw_job, str) and raw_job and isinstance(raw_att, str) and raw_att:
        job_id, attempt_id = raw_job, raw_att
    else:
        raw_req = active_attempt.get("run_request_id")
        if not isinstance(raw_req, str) or not raw_req:
            return None
        resolved = _lookup_request_attempt(queue_state, raw_req)
        if resolved is None:
            return None
        job_id, attempt_id = resolved
    job = find_queue_job(queue_state, job_id)
    if job is None or job.get("plan_id") != expected_plan_id:
        return None
    recorded_sha = active_attempt.get("plan_sha256")
    if isinstance(recorded_sha, str) and recorded_sha and job.get("plan_sha256") != recorded_sha:
        return None
    return job_id, attempt_id


def _verified_bundle_dir(store: FileStore, terminal: JsonObject) -> Path | None:
    raw_bundles = terminal.get("result_bundles")
    if not isinstance(raw_bundles, list) or not raw_bundles:
        return None
    bundle_rel = require_string(require_array(raw_bundles, "result_bundles")[0], "result_bundle")
    bundle_dir = store.root.resolve(strict=True) / bundle_rel
    report_path = bundle_dir / "report.json"
    if bundle_dir.is_symlink() or report_path.is_symlink() or not report_path.is_file():
        return None
    return bundle_dir


def _load_owned_terminal_attempt(
    store: FileStore, job_id: str, attempt_id: str
) -> JsonObject | None:
    attempt_path = store.attempts_path / f"{attempt_id}.json"
    if attempt_path.is_symlink() or not attempt_path.is_file():
        return None
    try:
        terminal = load_json(attempt_path, "terminal attempt", canonical=True)
    except BenchmarkError:
        return None
    if (
        terminal.get("schema") != ATTEMPT_SCHEMA
        or terminal.get("attempt_id") != attempt_id
        or terminal.get("job_id") != job_id
    ):
        return None
    return terminal


def _cancel_owned_orphan_attempt(store: FileStore, job_id: str, attempt_id: str) -> bool:
    if store.runner_is_active():
        raise BenchmarkError(
            "BENCH_RUNNER_ACTIVE",
            "another benchmark runner is currently active on this state root",
        )
    with store.runner_authority():
        if store.attempt_is_terminal(attempt_id):
            return False
        store.finish_attempt(
            job_id,
            attempt_id,
            {
                "schema": ATTEMPT_SCHEMA,
                "job_id": job_id,
                "attempt_id": attempt_id,
                "status": "cancelled",
                "error_code": "BENCH_CANCELLED",
                "superseded_attempt_ids": [],
            },
        )
        return True


def _is_cold_missing_answer_adoption(entry: JsonObject, bundle_dir: Path | None) -> bool:
    check = entry.get("reference_check")
    if (
        entry.get("error_code") != NO_ANSWER_CODE
        or not isinstance(check, dict)
        or check.get("reason") != NO_ANSWER_REASON
        or bundle_dir is None
    ):
        return False
    plan_file = bundle_dir / "plan.json"
    return plan_file.is_file() and not plan_file.is_symlink()


def _persist_adopted_attempt(
    handle: CampaignStateHandle,
    point: tuple[str, str, int],
    adopted_outcome: tuple[JsonObject, str | None, Path | None],
    *,
    is_canary_recheck: bool,
) -> None:
    stage_id, route_id, attempt_number = point
    entry, trigger, bundle_dir = adopted_outcome
    entry["adopted_from_running"] = True
    if bundle_dir is not None and (bundle_dir / "report.json").is_file():
        entry["report_sha256"] = sha256_bytes(read_regular_file(bundle_dir / "report.json"))
    if stage_id == STAGE_FORWARD_B1 and attempt_number == 1:
        if (
            not is_canary_recheck
            and handle.state.get("batch1_canary_verified") is not True
            and handle.state.get("batch1_canary_recheck_done") is not True
            and _is_cold_missing_answer_adoption(entry, bundle_dir)
        ):
            record_canary_bootstrap_pending(handle, route_id, entry)
            return
        if is_canary_recheck:
            handle.state["batch1_canary_recheck_done"] = True
            handle.state["batch1_canary_route_id"] = route_id
            record = get_or_create_route_record(handle.state, stage_id, route_id)
            initial = record.get("canary_bootstrap_entry")
            if isinstance(initial, dict):
                entry["bootstrap_initial_attempt"] = {
                    "result_bundle": initial.get("result_bundle"),
                    "error_code": initial.get("error_code"),
                }
        elif (
            handle.state.get("batch1_canary_verified") is not True
            and handle.state.get("batch1_canary_route_id") is None
        ):
            handle.state["batch1_canary_route_id"] = route_id
    record_attempt_result(
        handle,
        stage_id,
        route_id,
        AttemptOutcome(attempt_number=attempt_number, attempt_record=entry, retry_trigger=trigger),
    )


def _recover_one_running_route(
    store: FileStore,
    handle: CampaignStateHandle,
    point: tuple[str, str, str],
    adopt_fn: AdoptAttemptFn | None,
) -> str:
    stage_id, route_id, expected_plan_id = point
    record = get_or_create_route_record(handle.state, stage_id, route_id)
    active = require_object(
        record.get("active_attempt", {}), f"{stage_id}:{route_id} active_attempt"
    )
    attempt_number = require_integer(active.get("attempt_number", 1), 1, 2, "attempt")
    is_canary_recheck = active.get("canary_recheck") is True
    owned = _resolve_owned_job_and_attempt(store, active, expected_plan_id)
    cleaned_attempt: str | None = None
    if owned is not None:
        job_id, attempt_id = owned
        terminal = _load_owned_terminal_attempt(store, job_id, attempt_id)
        if terminal is None:
            if _cancel_owned_orphan_attempt(store, job_id, attempt_id):
                cleaned_attempt = attempt_id
            else:
                terminal = _load_owned_terminal_attempt(store, job_id, attempt_id)
        if (
            terminal is not None
            and terminal.get("status") in {"succeeded", "failed"}
            and adopt_fn is not None
        ):
            bundle_dir = _verified_bundle_dir(store, terminal)
            if terminal.get("status") == "succeeded" and bundle_dir is None:
                raise BenchmarkError(
                    "BENCH_CAMPAIGN_STATE",
                    f"terminal succeeded store attempt {attempt_id} lacks verified report.json",
                )
            entry, trigger = adopt_fn(stage_id, route_id, attempt_number, terminal, bundle_dir)
            _persist_adopted_attempt(
                handle,
                (stage_id, route_id, attempt_number),
                (entry, trigger, bundle_dir),
                is_canary_recheck=is_canary_recheck,
            )
            return "adopted"
    interrupted = cast(list[JsonValue], record.setdefault("interrupted_attempts", []))
    interrupted.append(
        {
            "attempt_number": attempt_number,
            "job_id": owned[0] if owned is not None else active.get("job_id"),
            "attempt_id": owned[1] if owned is not None else active.get("attempt_id"),
            "started_at_utc": active.get("started_at_utc"),
            "detected_at_utc": utc_now(),
            **({"cleaned_store_attempts": [cleaned_attempt]} if cleaned_attempt else {}),
        }
    )
    record.pop("active_attempt", None)
    if is_canary_recheck and isinstance(record.get("canary_bootstrap_entry"), dict):
        record.pop("pending_attempt_number", None)
        record["status"] = (
            CANARY_RECHECK_NEEDED
            if handle.state.get("batch1_answer_generated") is True
            else CANARY_ANSWER_NEEDED
        )
    else:
        record["status"] = "interrupted_pending"
        record["pending_attempt_number"] = attempt_number
    return "interrupted"


def recover_running_state(
    store: FileStore,
    handle: CampaignStateHandle,
    routes_by_id: Mapping[str, CampaignRoute],
    *,
    adopt_fn: AdoptAttemptFn | None = None,
) -> tuple[list[str], list[str]]:
    """Adopt verified campaign-owned terminal attempts or cancel ONLY campaign-owned orphans."""
    stages = require_object(handle.state["stages"], "campaign stages")
    adopted: list[str] = []
    interrupted_recovered: list[str] = []
    for stage_id in STAGE_ORDER:
        routes = require_object(
            require_object(stages[stage_id], stage_id)["routes"], f"{stage_id} routes"
        )
        for route_id in sorted(routes):
            record = require_object(routes[route_id], f"{stage_id}:{route_id}")
            if record.get("status") != "running":
                continue
            route = routes_by_id.get(route_id)
            active = record.get("active_attempt")
            fallback_plan = active.get("plan_id") if isinstance(active, dict) else None
            expected_plan = (
                expected_point_plan_id(stage_id, route)
                if route is not None
                else (fallback_plan if isinstance(fallback_plan, str) else "")
            )
            outcome = _recover_one_running_route(
                store, handle, (stage_id, route_id, expected_plan), adopt_fn
            )
            label = f"{stage_id}:{route_id}"
            (adopted if outcome == "adopted" else interrupted_recovered).append(label)
    if interrupted_recovered:
        save_campaign_state(handle.path, handle.state)
    return adopted, interrupted_recovered


def _adopt_training_entry(
    context: tuple[Path, FileStore, Path],
    route: CampaignRoute,
    terminal: JsonObject,
    *,
    succeeded: bool,
) -> JsonObject:
    root, store, tuning_store = context
    route_id = route.route_id

    def _failure_receipt() -> str | None:
        return receipt_for_adopted_job(root, store, route, terminal, tuning_store)

    if not succeeded:
        return build_failed_training_entry_from_attempt(
            route_id, terminal, training_fill_receipt=_failure_receipt()
        )
    try:
        receipt_rel = relative_receipt_path(
            store, verify_adopted_training_replay(root, store, route, terminal, tuning_store)
        )
    except BenchmarkError as error:
        return build_failed_training_entry_from_attempt(
            route_id, terminal, error=error, training_fill_receipt=_failure_receipt()
        )
    return attach_training_fill_receipt(
        build_training_entry_from_attempt(root, store, route_id, terminal), receipt_rel
    )


def make_adoption_handler(
    root: Path,
    store: FileStore,
    all_routes_by_id: Mapping[str, CampaignRoute],
    tuning_store: Path,
) -> AdoptAttemptFn:
    """Build the real crash-window adoption callback for forward and training stages."""
    resolved_store = store.root.resolve(strict=True)

    def _adopt(
        stage_id: str,
        route_id: str,
        attempt_number: int,
        terminal: JsonObject,
        bundle_dir: Path | None,
    ) -> tuple[JsonObject, str | None]:
        route = all_routes_by_id.get(route_id)
        if route is None:
            raise BenchmarkError(
                "BENCH_CAMPAIGN_STATE",
                f"cannot adopt {stage_id} attempt for unknown route {route_id!r}",
            )
        succeeded = terminal.get("status") == "succeeded" and bundle_dir is not None
        if stage_id in {STAGE_FORWARD_B1, STAGE_FORWARD_B16K}:
            entry = (
                adopt_forward_entry_from_bundle(root, store, route, terminal, tuning_store)
                if succeeded
                else build_failed_forward_entry_from_attempt(root, store, route, terminal)
            )
            trigger = (
                classify_forward_retry(root, resolved_store, entry) if attempt_number == 1 else None
            )
            return entry, trigger
        entry = _adopt_training_entry(
            (root, store, tuning_store),
            route,
            terminal,
            succeeded=succeeded,
        )
        trigger = training_retry_trigger(store, entry) if attempt_number == 1 else None
        return entry, trigger

    return _adopt


__all__ = [
    "AdoptAttemptFn",
    "campaign_coordinator_lock",
    "expected_point_plan_id",
    "make_adoption_handler",
    "recover_running_state",
]
