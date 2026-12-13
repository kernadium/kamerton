"""Aggregate actual complete point costs across the existing comparison lifecycle."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
    validate_relative_path,
)
from ..runtime.route_inputs import authenticated_reference
from ..storage.store import FileStore
from .diagnostics import wall_time_breakdown
from .wall_cost import cost_path, disclose_point_cost

SCHEMA = "kamerton.comparison-wall-cost/v1"
SCOPE = "comparison_entry_through_completed_result_replay_excluding_cost_receipt"
_ROOT = Path(__file__).resolve().parents[5]
_MAXIMUM_NS = (1 << 63) - 1
_FIELDS = frozenset(
    {"schema", "scope", "binding", "started_ns", "completed_ns", "points", "breakdown"}
)


def _document(root: Path, reference: JsonValue) -> JsonObject:
    return parse_json_bytes(
        authenticated_reference(root, require_object(reference, "reference")), "comparison evidence"
    )


def _bundles(root: Path, terminal: JsonObject) -> list[str]:
    bundles = [
        require_string(_document(root, reference)["bundle"], "point bundle")
        for reference in require_array(terminal["runs"], "all comparison runs")
    ]
    if len(bundles) != len(set(bundles)):
        raise BenchmarkError(
            "BENCH_WALL_CHRONOLOGY", "comparison point denominator repeats a bundle"
        )
    return bundles


def _binding(directory: Path) -> JsonObject:
    return {
        "comparison_id": directory.name,
        "declaration_sha256": sha256_bytes(read_regular_file(directory / "declaration.json")),
        "complete_sha256": sha256_bytes(read_regular_file(directory / "complete.json")),
    }


def _point(root: Path, relative: str) -> tuple[JsonObject, JsonObject | None]:
    bundle = root / validate_relative_path(relative, "point bundle")
    raw = load_json(bundle / "raw.json", "point raw", canonical=True, document_kind="raw")
    disclosure = disclose_point_cost(bundle, raw)
    if disclosure["status"] != "observed":
        return {"bundle": relative, "receipt": None, "status": "not_measured"}, None
    path = cost_path(bundle)
    payload = read_regular_file(path)
    receipt = require_object(disclosure["receipt"], "cost receipt")
    if receipt["sha256"] != sha256_bytes(payload):
        raise BenchmarkError(
            "BENCH_WALL_CHRONOLOGY", "point cost changed while comparison replayed"
        )
    record = parse_json_bytes(payload, "point cost")
    return {
        "bundle": relative,
        "status": "observed",
        "receipt": {
            "path": path.relative_to(root).as_posix(),
            "byte_count": len(payload),
            "sha256": receipt["sha256"],
        },
    }, record


def _aggregate(started: int, completed: int, records: list[JsonObject]) -> JsonObject:
    timed = 0
    design = dict.fromkeys(("calibration", "pilot", "memory", "warmup"), 0)
    overhead = dict.fromkeys(("initialization", "fitness", "ready", "finish", "unattributed"), 0)
    previous = started
    point_total = 0
    ordered = sorted(
        records,
        key=lambda row: require_integer(row["started_ns"], started, completed, "point start"),
    )
    for record in ordered:
        begin = require_integer(record["started_ns"], previous, completed, "point start")
        end = require_integer(record["completed_ns"], begin + 1, completed, "point completion")
        breakdown = require_object(record["breakdown"], "actual point costs")
        point_total += end - begin
        if breakdown["total_ns"] != end - begin:
            raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "point range and cost total differ")
        timed += require_integer(breakdown["scored_work_ns"], 0, end - begin, "scored cost")
        for source, target in (("design_unscored_ns", design), ("overhead_phases_ns", overhead)):
            values = require_object(breakdown[source], "cost parts")
            if set(values) != set(target):
                raise BenchmarkError(
                    "BENCH_WALL_CHRONOLOGY", "complete point cost categories are required"
                )
            for name, value in values.items():
                target[name] += require_integer(value, 0, end - begin, "point cost part")
        previous = end
    overhead["unattributed"] += completed - started - point_total
    return wall_time_breakdown(completed - started, timed, dict(design), dict(overhead))


def _derive(
    root: Path, directory: Path, started: int, completed: int
) -> tuple[list[JsonValue], JsonObject]:
    terminal = load_json(directory / "complete.json", "comparison completion", canonical=True)
    if terminal.get("failure") is not None:
        return [], {
            "status": "not_measured",
            "reason": "failed_comparison_invocation_chronology_is_incomplete",
        }
    points: list[JsonValue] = []
    records: list[JsonObject] = []
    for relative in _bundles(root, terminal):
        point, record = _point(root, relative)
        points.append(point)
        if record is not None:
            records.append(record)
    if not points or len(records) != len(points):
        return points, {
            "status": "not_measured",
            "reason": "complete_comparison_point_costs_not_retained",
        }
    return points, _aggregate(started, completed, records)


def retain_comparison_cost(store: FileStore, directory: Path, started: int, completed: int) -> None:
    points, breakdown = _derive(store.root, directory, started, completed)
    record: JsonObject = {
        "schema": SCHEMA,
        "scope": SCOPE,
        "binding": _binding(directory),
        "started_ns": started,
        "completed_ns": completed,
        "points": points,
        "breakdown": breakdown,
    }
    validate_public_document(_ROOT, "comparison-wall-cost.schema.json", record)
    store.create_once_json(directory / "wall.cost.json", record)


def disclose_comparison_cost(root: Path, directory: Path) -> JsonObject:
    path = directory / "wall.cost.json"
    if not path.exists():
        return {"status": "not_measured", "reason": "complete_comparison_cost_receipt_not_retained"}
    payload = read_regular_file(path)
    record = load_json(path, "comparison cost", canonical=True)
    validate_public_document(_ROOT, "comparison-wall-cost.schema.json", record)
    require_exact_fields(record, _FIELDS, "comparison cost")
    if (
        record["schema"] != SCHEMA
        or record["scope"] != SCOPE
        or record["binding"] != _binding(directory)
    ):
        raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "comparison cost scope/identity differs")
    started = require_integer(record["started_ns"], 0, _MAXIMUM_NS, "comparison start")
    completed = require_integer(
        record["completed_ns"], started + 1, _MAXIMUM_NS, "comparison completion"
    )
    points, breakdown = _derive(root, directory, started, completed)
    if (
        points != record["points"]
        or breakdown != record["breakdown"]
        or read_regular_file(path) != payload
    ):
        raise BenchmarkError(
            "BENCH_WALL_CHRONOLOGY", "comparison cost does not replay from complete point evidence"
        )
    return {
        **breakdown,
        "scope": SCOPE,
        "receipt": {"name": path.name, "byte_count": len(payload), "sha256": sha256_bytes(payload)},
        "claim": "diagnostic_not_speed_or_publication_authority",
    }
