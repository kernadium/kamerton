"""Sequencing inside the existing queue and continuously held machine lock."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from ..comparison.comparison_inputs import comparison_failure_evidence
from ..comparison.comparison_statistics import ARM_ORDER
from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_integer, require_object
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from .tuning_parameters import MAXIMUM_SCORED_BLOCKS
from .tuning_plan import common_warm_work, comparison_result, invocation_context, pilot_freeze


def _require_completion_bounds(value: JsonObject, deadline: int, stage: str) -> None:
    if time.perf_counter_ns() >= deadline:
        raise BenchmarkError("BENCH_TUNING_WALL", "completion exceeded the original wall cap")
    if stage == "arm_memory":
        report = require_object(require_object(value["report"], "report")["tuning"], "tuning")
        if report["fitness_complaints"]:
            raise BenchmarkError("BENCH_MEAS_FITNESS", "arm memory machine checks failed")


def collect_tuning_comparison(
    store: FileStore,
    directory: Path,
    declaration: JsonObject,
    invoke: Callable[[str, int, JsonObject], JsonObject],
) -> None:
    config = require_object(declaration["tuning"], "tuning")
    started = time.perf_counter_ns()
    deadline = started + int(str(config["wall_budget_seconds"])) * 1_000_000_000
    references: list[JsonValue] = []
    runs: list[JsonObject] = []
    freeze: JsonObject | None = None
    failure: JsonObject | None = None
    warm = 0

    def run(label: str, stage: str) -> JsonObject:
        if time.perf_counter_ns() >= deadline:
            raise BenchmarkError("BENCH_TUNING_WALL", "comparison reached its declared wall cap")
        ordinal = len(runs)
        context = invocation_context(declaration, (stage, ordinal, label), deadline, warm)
        value = invoke(label, ordinal, context)
        path = directory / f"run-{ordinal:06d}.json"
        store.create_once_json(path, value, document_kind="comparison_run")
        references.append(file_record(store.root, path))
        runs.append(value)
        _require_completion_bounds(value, deadline, stage)
        return value

    try:
        if config["transport"] == "ordinary_session":
            stability = [
                run_warm_stability(run(label, "warm_calibration"))
                for label in ("baseline", "change")
            ]
            warm = common_warm_work(stability)
        pilot: list[JsonObject] = []
        for _block in range(int(str(config["pilot_block_count"]))):
            pilot.extend(run(label, "pilot") for label in ARM_ORDER)
        freeze = pilot_freeze(pilot, declaration, started, time.perf_counter_ns(), warm)
        freeze["pilot_runs"] = list(references)
        store.create_once_json(directory / "tuning-freeze.json", freeze)
        count = require_integer(
            require_object(freeze["plan"], "plan")["scored_block_count"],
            0,
            MAXIMUM_SCORED_BLOCKS,
            "frozen scored blocks",
        )
        if count == 0:
            raise BenchmarkError(
                "BENCH_TUNING_BUDGET", "pilot leaves insufficient budget for a fixed score"
            )
        for _block in range(count):
            for label in ARM_ORDER:
                run(label, "score")
        # Both separate untimed collectors start only after the FINAL complete scored block.
        for label in ("baseline", "change"):
            run(label, "arm_memory")
    except BenchmarkError as error:
        attempts = comparison_failure_evidence(store.root, str(declaration["comparison_id"]))
        failure = {"error_code": error.code, "message": str(error), "attempts": attempts}
    terminal: JsonObject = {
        "declaration": file_record(store.root, directory / "declaration.json"),
        "runs": references,
        "tuning_freeze": file_record(store.root, directory / "tuning-freeze.json")
        if freeze
        else None,
        "result": comparison_result(runs, freeze, failure is not None),
        "failure": failure,
        "started_ns": started,
        "finished_ns": time.perf_counter_ns(),
    }
    store.create_once_json(directory / "complete.json", terminal)


def run_warm_stability(run: JsonObject) -> JsonObject:
    raw = require_object(run["raw"], "raw")
    sample = require_object(require_object(raw["tuning"], "tuning")["sample"], "sample")
    # The timed sample's retained session frame records are separately checked by ordinary replay.
    return require_object(sample.get("session_stability"), "session stability")
