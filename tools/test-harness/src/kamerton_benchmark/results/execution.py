"""Optimistic development orchestration into immutable, fully cross-bound cell results."""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..measurement.measurement_execution import CellAttempt, CellWork, run_measurement_cell
from ..measurement.measurement_routes import (
    reverify_measurement_route,
    validated_cell_standalone_cpu,
)
from ..models import BenchmarkPlan, is_measured_job, load_plan
from ..publication.wall_observation import SESSION_LOAD_SCOPE, ObservedSessionError
from ..runtime import runtime_identity
from ..storage.artifacts import file_record
from ..storage.queue_authority import machine_lock
from ..storage.queue_control import cancelled_evidence, queue_identifier, require_not_cancelled
from ..storage.store import ATTEMPT_SCHEMA, FileStore
from .busy_retries import MACHINE_BUSY, recorded_failure
from .report import CampaignContext, campaign_identity, expected_result_identity
from .verify import find_complete_result

_CELL_SCHEMA_FILE = "cell-artifact-manifest.schema.json"


def run_job(
    repository_root: Path,
    store: FileStore,
    job: JsonObject,
    attempt_id: str,
    *,
    retry_abandoned: bool,
    acquired_lock: JsonObject | None = None,
    adaptive_context: JsonObject | None = None,
    busy_retries: bool = False,
) -> JsonObject:
    """Run one queued job's cells as one attempt. With busy_retries, a refusal that only says the
    machine was busy is recorded as BENCH_MACHINE_BUSY, so the run can retry and later resume."""
    started_ns = time.perf_counter_ns()
    job_id = require_string(job.get("job_id"), "job_id")
    superseded: list[JsonValue] = []
    try:
        root = repository_root.resolve(strict=True)
        plan, declared_cells = _load_job_plan(root, job)
        nonmeasurement = not is_measured_job(plan)
        lock_context: AbstractContextManager[JsonObject | None]
        if acquired_lock is not None or nonmeasurement:
            lock_context = nullcontext(acquired_lock)
        else:
            lock_context = machine_lock(Path(str(plan.measurement_parameters["lock_identity"])))
        with lock_context as lock:
            context = CampaignContext(
                campaign_identity(job_id, plan, store.directory_identity),
                job_id,
                store.directory_identity,
                tuple(declared_cells),
                lock,
                None,
            )
            completed, skipped, bundles, rechecks = _run_cells(
                root,
                store,
                attempt_id,
                _Takeover(retry_abandoned=retry_abandoned, busy_retries=busy_retries),
                plan,
                context,
                superseded,
                adaptive_context,
            )
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, IndexError) as caught_error:
        error = (
            caught_error
            if isinstance(caught_error, BenchmarkError)
            else BenchmarkError(
                "BENCH_JOB_FAILED",
                "job input or filesystem is unavailable/malformed: " + str(caught_error),
            )
        )
        recorded = recorded_failure(error) if busy_retries else error
        fail_attempt(store, job_id, attempt_id, recorded, superseded)
        if error is caught_error:
            raise
        raise error from caught_error
    result: JsonObject = {
        "attempt_id": attempt_id,
        "campaign_id": context.campaign_id,
        "completed_cell_ids": completed,
        "job_id": job_id,
        "orchestration_only": True,
        "publication_eligible": False,
        "result_bundles": bundles,
        "scheduler_wall_duration_ns": max(1, time.perf_counter_ns() - started_ns),
        "skipped_cell_ids": skipped,
        "status": "succeeded",
    }
    return _finish_successful_attempt(store, job_id, attempt_id, result, superseded, rechecks)


def _load_job_plan(root: Path, job: JsonObject) -> tuple[BenchmarkPlan, list[str]]:
    if job.get("run_mode") != "development":
        raise BenchmarkError(
            "BENCH_RUN_MODE", "development orchestration executes development jobs only"
        )
    plan = load_plan(root, Path(require_string(job.get("plan_path"), "job plan path")))
    declared = [cell.cell_id for cell in plan.cells]
    queued = [
        require_string(require_object(value, "queue cell").get("cell_id"), "cell_id")
        for value in require_array(job.get("cells"), "queue cells")
    ]
    if (
        plan.source_sha256 != job.get("plan_sha256")
        or plan.plan_id != job.get("plan_id")
        or plan.decision_digests != job.get("decision_digests")
        or declared != queued
    ):
        raise BenchmarkError("BENCH_PLAN_DRIFT", "queued plan closure has changed")
    return plan, declared


@dataclass(frozen=True, slots=True)
class _Takeover:
    """When a new attempt may take a cell from the earlier attempt that claimed it.

    Never once the cell has a complete result. An attempt that left no terminal record (it was
    stopped) only with --retry-abandoned; an attempt that ended only because the machine was busy
    only with --retry-when-busy, so that its job runs again on the same queue job.
    """

    retry_abandoned: bool
    busy_retries: bool

    def allows(self, store: FileStore, previous: str, bank: Path, expected: JsonObject) -> bool:
        if store.attempt_is_terminal(previous):
            allowed = self.busy_retries and _ended_busy(store, previous)
        else:
            allowed = self.retry_abandoned
        return allowed and find_complete_result(bank, expected=expected) is None


def _ended_busy(store: FileStore, attempt_id: str) -> bool:
    """The attempt's terminal record says it failed only because the machine was busy."""
    path = store.attempts_path / f"{queue_identifier(attempt_id, 'attempt_id')}.json"
    record = load_json(path, "terminal attempt", canonical=True)
    return record.get("status") == "failed" and record.get("error_code") == MACHINE_BUSY


def _run_cells(
    root: Path,
    store: FileStore,
    attempt_id: str,
    takeover: _Takeover,
    plan: BenchmarkPlan,
    context: CampaignContext,
    superseded: list[JsonValue],
    adaptive_context: JsonObject | None = None,
) -> tuple[list[JsonValue], list[JsonValue], list[JsonValue], list[JsonValue]]:
    completed: list[JsonValue] = []
    skipped: list[JsonValue] = []
    bundles: list[JsonValue] = []
    rechecks: list[JsonValue] = []
    native_origins: dict[str, tuple[Path, JsonObject, str]] = {}
    for cell in plan.cells:
        require_not_cancelled(store, context.job_id)
        standalone_cpu = validated_cell_standalone_cpu(root, cell)
        cell_context = replace(
            context,
            source_identity=runtime_identity.source_identity(
                root, engine_id=cell.engine_id, standalone_cpu=standalone_cpu
            ),
        )
        expected = expected_result_identity(cell_context, plan, cell)
        bank = store.result_path(context.job_id, cell.cell_id)
        prior = find_complete_result(bank, expected=expected)
        if prior is not None:
            retained_binding = load_json(
                prior / "binding.json", "prior route binding", canonical=True
            )
            _remember_native_origin(
                store, prior, retained_binding, context.campaign_id, native_origins
            )
            directory = store.root / "runtime-rechecks" / attempt_id / cell.cell_id
            timeout = cell.effective_preparation_timeout_seconds
            replay = _reverify_prior_route(root, store, retained_binding, directory, timeout)
            rechecks.extend(replay)
            skipped.append(cell.cell_id)
            bundles.append(prior.relative_to(store.root).as_posix())
            continue

        def abandoned(
            old: str,
            result_bank: Path = bank,
            result_identity: JsonObject = expected,
        ) -> bool:
            return takeover.allows(store, old, result_bank, result_identity)

        previous = store.claim_cell(
            context.job_id,
            cell.cell_id,
            attempt_id,
            retry_abandoned=takeover.retry_abandoned or takeover.busy_retries,
            abandoned=abandoned,
        )
        if previous is not None:
            superseded.append(previous)
        bundle, won_publish = run_measurement_cell(
            root,
            store,
            CellWork(plan=plan, cell=cell),
            expected,
            CellAttempt(
                attempt_id=attempt_id,
                lock=context.measurement_lock,
                adaptive_context=adaptive_context,
                build_origin=native_origins.get(cell.engine_id),
            ),
        )
        if won_publish:
            retained_binding = load_json(
                bundle / "binding.json", "completed route binding", canonical=True
            )
            _remember_native_origin(
                store, bundle, retained_binding, context.campaign_id, native_origins
            )
        (completed if won_publish else skipped).append(cell.cell_id)
        bundles.append(bundle.relative_to(store.root).as_posix())
    return completed, skipped, bundles, rechecks


def _reverify_prior_route(
    root: Path,
    store: FileStore,
    binding: JsonObject,
    directory: Path,
    timeout_seconds: int,
) -> list[JsonObject]:
    reverify_measurement_route(
        root,
        binding,
        log_directory=directory,
        storage_owner=store,
        timeout_seconds=timeout_seconds,
    )
    return [
        file_record(store.root, path) for path in sorted(directory.rglob("*")) if path.is_file()
    ]


def _remember_native_origin(
    store: FileStore,
    bundle: Path,
    binding: JsonObject,
    campaign_id: str,
    origins: dict[str, tuple[Path, JsonObject, str]],
) -> None:
    """Carry only a fresh HIP receipt forward; reuse references resolve to their original."""
    if binding.get("engine_id") != "cpp_hip":
        return
    if "build_origin" in binding:
        reference = require_object(binding["build_origin"], "native build origin")
        relative = require_string(reference.get("bundle_path"), "origin bundle path")
        source = store.root / relative
        source_binding = load_json(
            source / "binding.json", "original build binding", canonical=True
        )
        if "build_origin" in source_binding:
            return
        origins["cpp_hip"] = (source, source_binding, campaign_id)
        return
    origins["cpp_hip"] = (bundle, binding, campaign_id)


def _finish_successful_attempt(
    store: FileStore,
    job_id: str,
    attempt_id: str,
    result: JsonObject,
    superseded: list[JsonValue],
    rechecks: list[JsonValue],
) -> JsonObject:
    terminal = store.finish_attempt(
        job_id,
        attempt_id,
        {
            **result,
            "schema": ATTEMPT_SCHEMA,
            "superseded_attempt_ids": superseded,
            "runtime_rechecks": rechecks,
        },
    )
    if terminal["status"] == "superseded":
        raise BenchmarkError("BENCH_ATTEMPT_SUPERSEDED", "attempt was superseded")
    return result


def _attach_error_exit_evidence(result: JsonObject, error: BenchmarkError | OSError) -> None:
    if not isinstance(error, BenchmarkError):
        return
    if type(error.exit_status) is int:
        result["exit_status"] = error.exit_status
    if error.has_valid_failed_report:
        result["has_valid_failed_report"] = True
    message = str(error).strip()
    if message:
        result["error_message"] = message


def fail_attempt(
    store: FileStore,
    job_id: str,
    attempt_id: str,
    error: BenchmarkError | OSError,
    superseded: list[JsonValue],
) -> None:
    code = error.code if isinstance(error, BenchmarkError) else "BENCH_FILESYSTEM"
    result: JsonObject = {
        "attempt_id": attempt_id,
        "error_code": code,
        "job_id": job_id,
        "schema": ATTEMPT_SCHEMA,
        "status": "cancelled"
        if code == "BENCH_CANCELLED"
        else "superseded"
        if code == "BENCH_ATTEMPT_SUPERSEDED"
        else "failed",
        "superseded_attempt_ids": superseded,
    }
    _attach_error_exit_evidence(result, error)
    if code == "BENCH_UNMEASURABLE_PLAN_LIMITS":
        result["measurement_outcome"] = "unmeasurable_within_plan_limits"
        result["permanent_engine_property"] = False
    adaptive_paths = sorted(store.attempts_path.glob("adaptive/*/" + attempt_id + ".*/*.json"))
    if adaptive_paths:
        result["partial_evidence"] = [file_record(store.root, path) for path in adaptive_paths]
    if code == "BENCH_CANCELLED":
        # run_job reaches this only after the worker context has joined cleanup.
        result["partial_evidence"] = [
            *[file_record(store.root, path) for path in adaptive_paths],
            *cancelled_evidence(store, job_id),
        ]
    if isinstance(error, ObservedSessionError):
        error.verify(store.root, job_id, attempt_id)
        result["load_scope"] = SESSION_LOAD_SCOPE
        result["load_to_ready"] = list(error.observations)
        if not error.failing_load_recorded:
            result["failing_session_load"] = {"status": "not_recorded"}
        evidence = [
            *require_array(result.get("partial_evidence", []), "partial evidence"),
            *error.evidence,
        ]
        records = {
            str(require_object(value, "file reference")["path"]): value for value in evidence
        }
        result["partial_evidence"] = [records[path] for path in sorted(records)]
    terminal = store.finish_attempt(job_id, attempt_id, result)
    if terminal["status"] == "superseded" and code != "BENCH_ATTEMPT_SUPERSEDED":
        raise BenchmarkError(
            "BENCH_ATTEMPT_SUPERSEDED", "attempt was superseded before termination"
        ) from error


__all__ = ["run_job"]
