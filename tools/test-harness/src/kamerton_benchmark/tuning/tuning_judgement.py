"""Retained engineering judgement, separate from statistical direction and source landing."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from ..storage.artifacts import file_record
from ..storage.queue_control import validate_actor
from ..storage.store import FileStore

_MAXIMUM_COST_RECORDS = 4096

_JUDGEMENT_FIELDS = frozenset(
    {
        "action",
        "rationale",
        "new_paths",
        "special_cases",
        "architecture_specific_paths",
        "portability_cost",
        "maintenance_cost",
        "numerical_risk",
    }
)


def validate_judgement(value: JsonValue) -> JsonObject:
    result = require_object(value, "tuning judgement")
    require_exact_fields(result, _JUDGEMENT_FIELDS, "tuning judgement")
    if result["action"] not in {"keep", "drop", "refer_to_maintainer"}:
        raise BenchmarkError("BENCH_TUNING_JUDGEMENT", "unknown engineering judgement")
    for field in ("rationale", "portability_cost", "maintenance_cost", "numerical_risk"):
        require_string(result[field], field)
        if not str(result[field]).strip():
            raise BenchmarkError(
                "BENCH_TUNING_JUDGEMENT", "engineering costs need explicit reasons"
            )
    for field in ("new_paths", "special_cases", "architecture_specific_paths"):
        rows = require_array(result[field], field)
        if len(rows) > _MAXIMUM_COST_RECORDS or any(
            not isinstance(row, str) or not row.strip() for row in rows
        ):
            raise BenchmarkError(
                "BENCH_TUNING_JUDGEMENT", "invalid bounded engineering cost record"
            )
    return result


def record_judgement(
    store: FileStore,
    directory: Path,
    report: JsonObject,
    judgement: JsonValue,
) -> JsonObject:
    if report.get("mode") != "tuning_v1":
        raise BenchmarkError(
            "BENCH_TUNING_JUDGEMENT", "judgement needs an authenticated tuning result"
        )
    value = validate_judgement(judgement)
    result = require_object(report["result"], "paired result")
    document: JsonObject = {
        "comparison": file_record(store.root, directory / "complete.json"),
        "result": result,
        "actor": store.actor,
        "judgement": value,
        "directly_kept_slowdown": value["action"] == "keep" and result["direction"] == "slower",
        "source_landing_authorized": False,
    }
    store.create_once_json(directory / "judgement.json", document)
    return file_record(store.root, directory / "judgement.json")


def retained_judgement(root: Path, directory: Path, result: JsonObject) -> JsonObject | None:
    path = directory / "judgement.json"
    if not path.exists():
        return None
    document = load_json(path, "engineering judgement", canonical=True)
    require_exact_fields(
        document,
        frozenset(
            {
                "comparison",
                "result",
                "actor",
                "judgement",
                "directly_kept_slowdown",
                "source_landing_authorized",
            }
        ),
        "engineering judgement record",
    )
    value = validate_judgement(document["judgement"])
    try:
        validate_actor(document["actor"])
    except BenchmarkError as caught_error:
        raise BenchmarkError(
            "BENCH_TUNING_JUDGEMENT", "judgement/result binding differs"
        ) from caught_error
    if (
        document["comparison"] != file_record(root, directory / "complete.json")
        or document["result"] != result
        or document["source_landing_authorized"] is not False
        or document["directly_kept_slowdown"]
        != (value["action"] == "keep" and result["direction"] == "slower")
    ):
        raise BenchmarkError("BENCH_TUNING_JUDGEMENT", "judgement/result binding differs")
    return file_record(root, path)
