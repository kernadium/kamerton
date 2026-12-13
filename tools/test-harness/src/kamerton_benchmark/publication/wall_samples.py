"""Read existing sample roles and actual worker/session clock anchors without estimating gaps."""

from __future__ import annotations

from pathlib import Path

from ..forward_session.parameters import SESSION_BASIS, is_session
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..train_session.parameters import TRAIN_SESSION_BASIS, is_train_session
from ..tuning.tuning_invocation import tuning_positions
from .wall_observation import wall_interval


def sample_categories(raw: JsonObject) -> list[tuple[JsonObject, str]]:
    if raw.get("report_kind") != "benchmark":
        return []
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if is_session(parameters) or is_train_session(parameters):
        basis = TRAIN_SESSION_BASIS if is_train_session(parameters) else SESSION_BASIS
        raise BenchmarkError(
            "BENCH_WALL_UNAVAILABLE",
            f"{basis} sessions have no tuning sample roles",
        )
    result: list[tuple[JsonObject, str]] = []
    if "tuning" not in raw:
        raise BenchmarkError("BENCH_WALL_UNAVAILABLE", "point has no tuning sample roles")
    metadata = require_object(raw["tuning"], "tuning")
    stage = require_object(metadata["context"], "context")["stage"]
    categories = {"score": "scored", "pilot": "pilot", "warm_calibration": "warmup"}
    if stage != "arm_memory":
        if not isinstance(stage, str) or stage not in categories:
            raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "unknown tuning design role")
        result.extend(
            (require_object(sample, "sample"), categories[stage])
            for sample, _position, _count in tuning_positions(raw)
        )
    return _finish_samples(raw, result)


def _finish_samples(
    raw: JsonObject, result: list[tuple[JsonObject, str]]
) -> list[tuple[JsonObject, str]]:
    if "memory_run" in raw:
        memory = require_object(raw["memory_run"], "memory run")
        if memory["status"] != "succeeded" or memory["sample"] is None:
            raise BenchmarkError(
                "BENCH_WALL_UNAVAILABLE", "failed memory-run chronology is incomplete"
            )
        result.append((require_object(memory["sample"], "memory sample"), "memory"))
    identities = [sample["sample_id"] for sample, _category in result]
    if len({str(value) for value in identities}) != len(identities):
        raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "sample cost denominator contains duplicates")
    return result


def _session_intervals(directory: Path, sample: JsonObject, category: str) -> list[JsonValue]:
    trace = load_json(directory / "session-trace.json", "session trace", canonical=True)
    exchanges = [
        require_object(value, "exchange")
        for value in require_array(trace["exchanges"], "exchanges")
    ]
    completed = [
        index
        for index, row in enumerate(exchanges)
        if require_object(row["acknowledgement"], "ACK")["kind"] == "completed"
    ]
    stage = require_object(trace["context"], "context")["stage"]
    result: list[JsonValue] = []
    for index, row in enumerate(exchanges):
        kind = require_object(row["acknowledgement"], "ACK")["kind"]
        role = (
            "finish"
            if kind == "finished"
            else "ready"
            if kind in ("ready", "empty")
            else "warmup"
            if stage == "warm_calibration" or index != completed[-1]
            else category
        )
        started, finished = wall_interval(row.get("wall_observation"), row["duration_ns"])
        result.append(
            {
                "sample_id": sample["sample_id"],
                "exchange": index,
                "category": role,
                "started_ns": started,
                "completed_ns": finished,
            }
        )
    return result


def sample_intervals(bundle: Path, raw: JsonObject) -> list[JsonValue]:
    result: list[JsonValue] = []
    for sample, category in sample_categories(raw):
        identity = require_string(sample["sample_id"], "sample id")
        directory = bundle / "samples" / identity
        if (directory / "session-trace.json").exists():
            result.extend(_session_intervals(directory, sample, category))
        else:
            response = load_json(
                directory / "worker-response.json", "worker response", canonical=True
            )
            if response.get("wall_observation") is None:
                raise BenchmarkError(
                    "BENCH_WALL_UNAVAILABLE", "actual ordinary clock anchors were not retained"
                )
            started, finished = wall_interval(response["wall_observation"], sample["duration_ns"])
            result.append(
                {
                    "sample_id": identity,
                    "exchange": None,
                    "category": category,
                    "started_ns": started,
                    "completed_ns": finished,
                }
            )
    return result
