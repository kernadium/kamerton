"""Source-bound diagnostic point costs outside immutable RESULT inventories."""

from __future__ import annotations

import time
from pathlib import Path

from ..adaptive.adaptive_budget import bundle_usage
from ..adaptive.adaptive_parameters import (
    MAXIMUM_EVIDENCE_BYTES,
    MAXIMUM_EVIDENCE_FILES,
    measurement_bounds,
)
from ..forward_session.parameters import SESSION_BASIS, is_session
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from ..storage.store import FileStore
from ..train_session.parameters import TRAIN_SESSION_BASIS, is_train_session
from .diagnostics import not_applicable_to_session, wall_time_breakdown
from .wall_samples import sample_intervals

SCHEMA = "kamerton.point-wall-cost/v1"
SCOPE = "point_preflight_through_immutable_result_adoption_excluding_cost_receipt"
_PHASES = frozenset({"initialization", "fitness", "ready", "collection", "finish"})
_FIELDS = frozenset(
    {
        "schema",
        "scope",
        "binding",
        "started_ns",
        "completed_ns",
        "phases",
        "sample_intervals",
        "breakdown",
    }
)
_MAXIMUM_NS = (1 << 63) - 1
_ROOT = Path(__file__).resolve().parents[5]


def cost_path(bundle: Path) -> Path:
    return bundle.with_name(bundle.name + ".cost.json")


def _binding(bundle: Path, raw: JsonObject) -> JsonObject:
    return {
        "result_identity": raw["result_identity"],
        "raw_sha256": sha256_bytes(read_regular_file(bundle / "raw.json")),
        "report_sha256": sha256_bytes(read_regular_file(bundle / "report.json")),
    }


def _check_retention(bundle: Path, raw: JsonObject, payload: bytes) -> None:
    usage = bundle_usage(bundle)
    count = require_integer(usage["file_count"], 0, MAXIMUM_EVIDENCE_FILES, "result files") + 1
    size = require_integer(usage["byte_count"], 0, MAXIMUM_EVIDENCE_BYTES, "result bytes") + len(
        payload
    )
    if count > MAXIMUM_EVIDENCE_FILES or size > MAXIMUM_EVIDENCE_BYTES:
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET", "result plus cost receipt exceeds unchanged hard caps"
        )
    # Session plans declare their limits in session_time_budget.
    bounds = measurement_bounds(require_object(raw["measurement_parameters"], "parameters"))
    if bounds is not None and (
        count > int(str(bounds["evidence_file_limit"]))
        or size > int(str(bounds["evidence_byte_limit"]))
    ):
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET", "cost receipt exceeds the point's declared evidence limits"
        )


def _partition(
    started: int, completed: int, phases: list[JsonValue], intervals: list[JsonValue]
) -> JsonObject:
    durations: dict[str, int] = dict.fromkeys(_PHASES, 0)
    parsed: list[tuple[int, int, str]] = []
    boundary = started
    for value in phases:
        row = require_object(value, "point phase")
        require_exact_fields(row, frozenset({"category", "started_ns", "completed_ns"}), "phase")
        name = row["category"]
        if not isinstance(name, str) or name not in _PHASES or row["started_ns"] != boundary:
            raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "phase scope/order/coverage differs")
        end = require_integer(row["completed_ns"], boundary, completed, "phase completion")
        parsed.append((boundary, end, name))
        durations[name] += end - boundary
        boundary = end
    if boundary != completed or {row[2] for row in parsed} != _PHASES:
        raise BenchmarkError(
            "BENCH_WALL_CHRONOLOGY", "complete point phase denominator is required"
        )
    design: dict[str, int] = {"calibration": 0, "pilot": 0, "memory": 0, "warmup": 0}
    overhead: dict[str, int] = {
        name: durations[name] for name in ("initialization", "fitness", "ready", "finish")
    }
    overhead["unattributed"] = durations["collection"]
    timed = 0
    previous = started
    ordered = sorted(
        (require_object(value, "invocation interval") for value in intervals),
        key=lambda row: require_integer(row["started_ns"], started, completed, "interval start"),
    )
    for row in ordered:
        begin = require_integer(row["started_ns"], previous, completed, "invocation start")
        end = require_integer(row["completed_ns"], begin, completed, "invocation completion")
        if not any(
            first <= begin <= end <= last and name == "collection" for first, last, name in parsed
        ):
            raise BenchmarkError(
                "BENCH_WALL_CHRONOLOGY", "invocation is outside its collection phase"
            )
        elapsed = end - begin
        category = row["category"]
        if category == "scored":
            timed += elapsed
        elif isinstance(category, str) and category in design:
            design[category] += elapsed
        elif category in ("ready", "finish"):
            overhead[str(category)] += elapsed
        else:
            raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "unknown invocation cost role")
        overhead["unattributed"] -= elapsed
        previous = end
    return wall_time_breakdown(
        completed - started,
        timed,
        dict(design),
        dict(overhead),
    )


def _breakdown(
    bundle: Path, raw: JsonObject, started: int, completed: int, phases: list[JsonValue]
) -> tuple[list[JsonValue], JsonObject]:
    try:
        intervals = sample_intervals(bundle, raw)
    except BenchmarkError as error:
        if error.code != "BENCH_WALL_UNAVAILABLE":
            raise
        _partition(started, completed, phases, [])
        return [], {"status": "not_measured", "reason": str(error)}
    return intervals, _partition(started, completed, phases, intervals)


class PointWallObserver:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.started = time.perf_counter_ns() if enabled else 0
        self.completed = self.started
        self.phases: list[JsonValue] = []

    def mark(self, category: str) -> None:
        if not self.enabled:
            return
        ended = time.perf_counter_ns()
        self.phases.append(
            {"category": category, "started_ns": self.completed, "completed_ns": ended}
        )
        self.completed = ended

    def retain(self, store: FileStore, bundle: Path, raw: JsonObject) -> None:
        intervals, breakdown = _breakdown(bundle, raw, self.started, self.completed, self.phases)
        record: JsonObject = {
            "schema": SCHEMA,
            "scope": SCOPE,
            "binding": _binding(bundle, raw),
            "started_ns": self.started,
            "completed_ns": self.completed,
            "phases": self.phases,
            "sample_intervals": intervals,
            "breakdown": breakdown,
        }
        validate_public_document(_ROOT, "point-wall-cost.schema.json", record)
        _check_retention(bundle, raw, canonical_json_bytes(record))
        store.create_once_json(cost_path(bundle), record)


def disclose_point_cost(bundle: Path, raw: JsonObject) -> JsonObject:
    """Replay a receipt's breakdown; sample roles exist for tuning results only.

    Every retained receipt is read, schema-checked, retention-checked, bound to its result and
    phase-ordered first. Forward-session results carry no sample roles, so only their breakdown is
    reported not applicable instead of replayed; a corrupt, unbound or mis-ordered session receipt
    is still refused.
    """
    path = cost_path(bundle)
    if not path.exists():
        return {"status": "not_measured", "reason": "complete_point_cost_receipt_not_retained"}
    payload = read_regular_file(path)
    record = load_json(path, "point cost receipt", canonical=True)
    validate_public_document(_ROOT, "point-wall-cost.schema.json", record)
    _check_retention(bundle, raw, payload)
    require_exact_fields(record, _FIELDS, "point cost receipt")
    if (
        record["schema"] != SCHEMA
        or record["scope"] != SCOPE
        or record["binding"] != _binding(bundle, raw)
    ):
        raise BenchmarkError("BENCH_WALL_CHRONOLOGY", "point cost scope/result binding differs")
    started = require_integer(record["started_ns"], 0, _MAXIMUM_NS, "point start")
    completed = require_integer(
        record["completed_ns"], started + 1, _MAXIMUM_NS, "point completion"
    )
    phases = require_array(record["phases"], "phases")
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if is_session(parameters) or is_train_session(parameters):
        _partition(started, completed, phases, [])
        basis = TRAIN_SESSION_BASIS if is_train_session(parameters) else SESSION_BASIS
        return not_applicable_to_session(
            "point_cost_sample_roles_do_not_classify_session_intervals",
            measurement_basis=basis,
        )
    intervals, breakdown = _breakdown(bundle, raw, started, completed, phases)
    if (
        intervals != record["sample_intervals"]
        or breakdown != record["breakdown"]
        or read_regular_file(path) != payload
    ):
        raise BenchmarkError(
            "BENCH_WALL_CHRONOLOGY", "point cost does not replay from actual observations"
        )
    return {
        **breakdown,
        "scope": SCOPE,
        "receipt": {"name": path.name, "byte_count": len(payload), "sha256": sha256_bytes(payload)},
        "claim": "diagnostic_not_speed_or_publication_authority",
    }
