"""Select each route's latest succeeded timing report per network from the queue and results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..forward_session.reference_record import load_reference_check
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..storage.queue_control import queue_attempt_id
from ..storage.store import FileStore
from ..supervision.engine_failure import OUT_OF_MEMORY_CODE, UNSUPPORTED_CODE
from .preview_routes import Network, Route

CORRECTNESS_SUFFIX = "-correctness"
_FAILED_STATUSES = frozenset({"failed", "cancelled", "interrupted"})
# Plain words for the failure codes a no-result row can show; any other code is named as it is.
_NOT_CHOSEN = "large batch not selected"
# A failure that names its cause gets a short status in the time column.
_STATUS_BY_CODE = {
    OUT_OF_MEMORY_CODE: "out of memory",
    UNSUPPORTED_CODE: "unsupported",
    "BENCH_ENGINE_TIMEOUT": "time limit reached",
    "BENCH_SESSION_TIMEOUT": "time limit reached",
    "BENCH_SESSION_WALL": "time limit reached",
}
_FAILURE_WORDS = {
    "BENCH_ARTIFACT_BUDGET": "its retained evidence exceeded the size limit",
    "BENCH_CANCELLED": "it was cancelled",
    "BENCH_ENGINE_BUILD": "the engine did not build",
    "BENCH_ENGINE_EXIT": "the engine stopped before finishing its work",
    OUT_OF_MEMORY_CODE: "the engine reported running out of memory",
    UNSUPPORTED_CODE: "the engine refused the request as unsupported",
    "BENCH_ENGINE_TIMEOUT": "it did not finish within the time limit",
    "BENCH_SESSION_CLEANUP_TIMEOUT": (
        "the engine did not exit cleanly after FINISH within the cleanup time limit"
    ),
    "BENCH_SESSION_TIMEOUT": "it did not finish within the session or step time limit",
    "BENCH_SESSION_WALL": "it did not finish within the plan's wall-time limit",
    "BENCH_JSON_SIZE": "a record exceeded its size limit",
    "BENCH_MEAS_FITNESS": "the machine was too busy to time it",
    "BENCH_ROUTE_ENVIRONMENT": "the route's runtime settings were refused",
    "BENCH_ROUTE_IDENTITY": "the route's identity did not match its plan",
    "BENCH_ROUTE_INPUT": "a route input did not match its plan",
    "BENCH_SESSION_EOF": "the engine closed the session early",
    "BENCH_TUNING_CHOICES_ROOT": "the folder for the engine's saved tuning was unavailable",
    "BENCH_TUNING_CHOICES_UNDECLARED": "the engine's saved tuning has no declared folder",
}


@dataclass(frozen=True, slots=True)
class Cell:
    """One route on one network: its shown report, or the plain reason there is none."""

    report: JsonObject | None
    started_unix_ms: int | None
    missing: str | None
    correctness: str | None
    reference: JsonObject | None = None
    bundle: Path | None = None
    status: str | None = None
    # The failed run's error code, when the cell shows a failure.
    error_code: str | None = None


def attempt_start_times(state: JsonObject) -> dict[str, int]:
    """Map queue attempt IDs to their authenticated request start timestamps."""
    return {
        queue_attempt_id(request): require_integer(
            request["requested_at_unix_ms"], 1, (1 << 53) - 1, "request time"
        )
        for request in (
            require_object(value, "queue request")
            for value in require_array(state["requests"], "queue requests")
        )
    }


def collect_cells(
    store: FileStore,
    routes: list[Route],
    networks: list[Network],
    *,
    plan_hashes: Mapping[str, str] | None = None,
) -> dict[tuple[str, str], Cell]:
    """Map (route plan id, network label) to that cell's latest succeeded timing evidence."""
    state = store.load_queue()
    started = attempt_start_times(state)
    succeeded, failed, finished = _latest_jobs(store, state, plan_hashes)
    cells: dict[tuple[str, str], Cell] = {}
    for route in routes:
        for network in networks:
            if network.plan_suffix is None:
                cells[route.plan_id, network.label] = Cell(None, None, _NOT_CHOSEN, None)
                continue
            plan_id = f"{route.plan_id}-{network.plan_suffix}"
            correctness = finished.get(plan_id + CORRECTNESS_SUFFIX)
            verdict = None if correctness is None else _correctness_words(correctness)
            shown = succeeded.get(plan_id)
            cells[route.plan_id, network.label] = (
                _failed_cell(failed.get(plan_id), verdict)
                if shown is None
                else _shown_cell(
                    store,
                    shown,
                    (plan_id, network.batch_size if network.large else None),
                    started,
                    verdict,
                )
            )
    return cells


def _failed_cell(job: JsonObject | None, verdict: str | None) -> Cell:
    """No shown result: the plain reason, and the short status a failure code names."""
    code = None if job is None or job["error_code"] is None else str(job["error_code"])
    return Cell(
        None,
        None,
        _missing_words(job),
        verdict,
        status=_STATUS_BY_CODE.get(str(code)),
        error_code=code,
    )


def _latest_jobs(
    store: FileStore, state: JsonObject, plan_hashes: Mapping[str, str] | None = None
) -> tuple[dict[str, JsonObject], dict[str, JsonObject], dict[str, JsonObject]]:
    """Per plan id: the latest succeeded job, latest failed job and latest finished job."""
    succeeded: dict[str, JsonObject] = {}
    failed: dict[str, JsonObject] = {}
    finished: dict[str, JsonObject] = {}
    # Queue order is the order jobs were added, so a later job overwrites an earlier one.
    for job in store.job_statuses(state):
        if job["removed"] is True:
            continue
        plan_id = require_string(job["plan_id"], "plan id")
        if plan_hashes is not None and job["plan_sha256"] != plan_hashes.get(plan_id):
            continue
        status = job["status"]
        if status == "succeeded":
            succeeded[plan_id] = job
        if status in _FAILED_STATUSES:
            failed[plan_id] = job
        if status in {"succeeded", "failed"}:
            finished[plan_id] = job
    return succeeded, failed, finished


def _batch_size(bundle: Path) -> int:
    workload = load_json(bundle / "profile.json", "result workload")
    configuration = require_object(workload["workload_configuration"], "workload configuration")
    return require_integer(configuration["batch_size"], 1, (1 << 31) - 1, "batch size")


def failure_words(code: str | None) -> str:
    if code is None:
        return "it failed without an error code"
    return _FAILURE_WORDS.get(code, f"it failed with error code {code}")


def _correctness_words(job: JsonObject) -> str:
    return "correctness run passed" if job["status"] == "succeeded" else "correctness run failed"


def _missing_words(job: JsonObject | None) -> str:
    if job is None:
        return "no run yet"
    if job["status"] == "interrupted":
        return "last run was interrupted"
    code = job["error_code"]
    return "last run failed: " + failure_words(None if code is None else str(code))


def _shown_cell(
    store: FileStore,
    job: JsonObject,
    planned: tuple[str, int | None],
    started: dict[str, int],
    verdict: str | None,
) -> Cell:
    plan_id, batch = planned
    job_id = require_string(job["job_id"], "job id")
    directory = store.result_path(job_id, plan_id)
    bundles = (
        sorted(
            path
            for path in directory.iterdir()
            if path.name.startswith("result-") and path.is_dir() and not path.is_symlink()
        )
        if directory.is_dir()
        else []
    )
    if len(bundles) != 1:
        return Cell(None, None, f"run succeeded but has {len(bundles)} result reports", verdict)
    report = load_json(
        bundles[0] / "report.json", "result report", canonical=True, document_kind="report"
    )
    if report.get("job_id") != job_id or report.get("plan_id") != plan_id:
        raise BenchmarkError(
            "BENCH_PREVIEW_REPORT", f"{job_id} result report names a different job or plan"
        )
    ran = None if batch is None else _batch_size(bundles[0])
    if ran != batch:
        # Never show a smaller (or larger) batch's time under this column's batch size.
        return Cell(None, None, f"result ran batch {ran}, not batch {batch}", verdict)
    attempt = job["latest_attempt_id"]
    started_ms = None if attempt is None else started.get(str(attempt))
    return Cell(report, started_ms, None, verdict, load_reference_check(bundles[0]), bundles[0])
