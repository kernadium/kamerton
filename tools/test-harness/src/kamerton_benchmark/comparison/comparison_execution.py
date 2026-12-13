"""Consecutive ordinary queue items, one continuous shared lock, no new measurement path."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from ..adaptive.adaptive_collection import AdaptiveLimitError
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
from ..models import BenchmarkPlan
from ..publication.comparison_cost import retain_comparison_cost
from ..results.execution import fail_attempt, run_job
from ..storage.artifacts import file_record
from ..storage.queue_authority import machine_lock, observe_held_lock
from ..storage.queue_control import queue_identifier
from ..storage.store import FileStore
from ..tuning.tuning_budget import verify_wall_basis
from ..tuning.tuning_comparison import collect_tuning_comparison
from ..tuning.tuning_history import verify_selection_history
from ..tuning.tuning_parameters import tuning_context
from .comparison_inputs import ComparisonRequest, prepare_comparison
from .comparison_replay import comparison_report, replay_runs
from .comparison_statistics import ARM_ORDER, compare_run_reports


class _RunJobOptions(TypedDict, total=False):
    """The optional keywords of run_job this call passes, present only when set."""

    adaptive_context: JsonObject


@dataclass(frozen=True, slots=True)
class QueueRun:
    root: Path
    plan: BenchmarkPlan
    revision: int
    identifier: str
    ordinal: int
    adaptive_context: JsonObject | None = None
    label: str | None = None


def run_comparison(store: FileStore, request: ComparisonRequest) -> JsonObject:
    """Keep the existing comparison and separately retain full-lifecycle diagnostic costs."""
    started = time.perf_counter_ns()
    _run_comparison(store, request)
    completed = time.perf_counter_ns()
    directory = (
        store.root / "comparisons" / queue_identifier(request.client_request_id, "comparison id")
    )
    retain_comparison_cost(store, directory, started, completed)
    return comparison_report(store.root, directory)


def _run_comparison(store: FileStore, request: ComparisonRequest) -> JsonObject:
    """The budget is immutable before any run; only inconclusive blocks are repeated."""
    identifier = queue_identifier(request.client_request_id, "comparison id")
    declaration, plans = prepare_comparison(request)
    references: list[JsonValue] = []
    with store.runner_authority(), machine_lock(Path(str(declaration["lock_identity"]))) as lock:
        declaration.update(comparison_id=identifier, measurement_lock=lock)
        directory = _retain_comparison_declaration(store, request, declaration, plans, lock)
        if "tuning" in declaration:
            collect_tuning_comparison(
                store,
                directory,
                declaration,
                lambda label, ordinal, context: _run_tuning_item(
                    store, request, plans, lock, (label, ordinal, context)
                ),
            )
            return comparison_report(store.root, directory)
        for block in range(require_integer(request.block_budget, 1, 3, "block budget")):
            for position, label in enumerate(ARM_ORDER):
                ordinal = block * len(ARM_ORDER) + position
                arm = request.baseline if label == "baseline" else request.change
                revision = request.expected_revision if ordinal == 0 else _revision(store)
                run = run_comparison_item(
                    store,
                    QueueRun(arm.root, plans[label], revision, identifier, ordinal, None),
                    lock,
                )
                path = directory / f"run-{ordinal:02d}.json"
                store.create_once_json(path, run, document_kind="comparison_run")
                references.append(file_record(store.root, path))
            reports, _runs = replay_runs(store.root, declaration, references)
            result = compare_run_reports(reports)
            if result["status"] != "inconclusive":
                break
        _complete_comparison(store, directory, references, result)
    return comparison_report(store.root, directory)


def _complete_comparison(
    store: FileStore,
    directory: Path,
    references: list[JsonValue],
    result: JsonObject,
) -> None:
    terminal: JsonObject = {
        "declaration": file_record(store.root, directory / "declaration.json"),
        "runs": references,
        "result": result,
    }
    store.create_once_json(directory / "complete.json", terminal)


def _retain_comparison_declaration(
    store: FileStore,
    request: ComparisonRequest,
    declaration: JsonObject,
    _plans: dict[str, BenchmarkPlan],
    _lock: JsonObject,
) -> Path:
    directory = store.create_directory(Path("comparisons") / str(declaration["comparison_id"]))
    if "tuning" in declaration:
        reference = require_object(declaration["tuning_declaration"], "tuning input")
        store.create_once_bytes(
            directory / "tuning-input.json",
            read_regular_file(
                request.baseline.root / require_string(reference["path"], "input path")
            ),
        )
        declaration["tuning_declaration"] = file_record(store.root, directory / "tuning-input.json")
        declaration["wall_budget_evidence"] = verify_wall_basis(
            store.root,
            declaration,
            replay=lambda prior: comparison_report(store.root, prior),
        )
    store.create_once_json(directory / "declaration.json", declaration)
    if "tuning" in declaration:
        verify_selection_history(
            store.root, declaration, lambda prior: comparison_report(store.root, prior)
        )
    return directory


def _run_tuning_item(
    store: FileStore,
    request: ComparisonRequest,
    plans: dict[str, BenchmarkPlan],
    lock: JsonObject,
    position: tuple[str, int, JsonObject],
) -> JsonObject:
    label, ordinal, context = position
    return run_comparison_item(
        store,
        QueueRun(
            (request.baseline if label == "baseline" else request.change).root,
            plans[label],
            request.expected_revision if ordinal == 0 else _revision(store),
            request.client_request_id,
            ordinal,
            context,
            label,
        ),
        lock,
    )


def _revision(store: FileStore) -> int:
    return require_integer(store.load_queue()["revision"], 0, (1 << 53) - 1, "revision")


def _require_live_lock(lock: JsonObject) -> None:
    if observe_held_lock(lock)["valid"] is not True:
        raise BenchmarkError("BENCH_COMPARISON_LOCK", "comparison lost its continuous shared lock")


def run_comparison_item(
    store: FileStore,
    item: QueueRun,
    lock: JsonObject,
) -> JsonObject:
    _require_live_lock(lock)
    item_id = f"comparison-{sha256_bytes(item.identifier.encode())[:24]}-{item.ordinal}"
    added, changed = store.add_job(
        item.plan,
        expected_revision=item.revision,
        client_request_id=f"{item_id}-add",
    )
    if not changed:
        raise BenchmarkError("BENCH_COMPARISON_REUSE", "comparison cannot reuse an old queue item")
    job_id = require_string(added["job_id"], "job id")
    job = next(value for value in store.jobs() if value["job_id"] == job_id)
    attempt = store.begin_attempt(
        job_id,
        expected_revision=_revision(store),
        client_request_id=f"{item_id}-run",
        retry_abandoned=False,
    )
    started = time.perf_counter_ns()
    adaptive_options = _RunJobOptions()
    if item.adaptive_context is not None:
        adaptive_options["adaptive_context"] = item.adaptive_context
    try:
        result = run_job(
            item.root,
            store,
            job,
            attempt,
            retry_abandoned=False,
            acquired_lock=lock,
            **adaptive_options,
        )
    except AdaptiveLimitError as limit:
        if tuning_context(item.adaptive_context) is None:
            raise
        code = "BENCH_TUNING_WALL" if str(limit) == "wall_time_seconds" else "BENCH_TUNING_LIMIT"
        error = BenchmarkError(code, "comparison reached its declared bound: " + str(limit))
        fail_attempt(store, job_id, attempt, error, [])
        raise error from limit
    finished = time.perf_counter_ns()
    _require_live_lock(lock)
    bundles = require_array(result["result_bundles"], "ordinary bundles")
    if len(bundles) != 1 or result["skipped_cell_ids"]:
        raise BenchmarkError(
            "BENCH_COMPARISON_REUSE", "comparison requires one fresh measured cell"
        )
    bundle = require_string(bundles[0], "bundle path")
    return {
        "ordinal": item.ordinal,
        "label": item.label or ARM_ORDER[item.ordinal % len(ARM_ORDER)],
        "started_ns": started,
        "finished_ns": finished,
        "bundle": bundle,
        "raw": load_json(
            store.root / bundle / "raw.json", "observations", canonical=True, document_kind="raw"
        ),
        "report": load_json(
            store.root / bundle / "report.json", "report", canonical=True, document_kind="report"
        ),
    }
