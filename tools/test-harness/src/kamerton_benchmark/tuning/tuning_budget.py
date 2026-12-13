"""Admission from replayed current-format invocation costs, never self-attested summaries."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    parse_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    validate_relative_path,
)
from ..runtime.route_inputs import authenticated_reference
from .tuning_history import raw_tuning_context
from .tuning_statistics import (
    DEFAULT_WALL_SECONDS,
    MAXIMUM_WALL_SECONDS,
    MINIMUM_PILOT_BLOCKS,
    MINIMUM_SCORED_BLOCKS,
)

_NS_PER_SECOND = 1_000_000_000
_ARMS = ("baseline", "change")
_COMPLETION_PATH_PARTS = 3
_ARM_MEMBERS_PER_BLOCK = 2


def wall_budget_basis(config: JsonObject) -> JsonObject | None:
    """The ordinary1800s cap needs no basis; any supplied basis uses the same closed shape."""
    wall = require_integer(config["wall_budget_seconds"], 1, MAXIMUM_WALL_SECONDS, "wall budget")
    basis = config.get("wall_budget_basis")
    if basis is None and wall <= DEFAULT_WALL_SECONDS:
        return None
    result = require_object(basis, "wall cost basis")
    require_exact_fields(
        result,
        frozenset({"comparison", "run_ordinals", "projected_minimum_wall_ns"}),
        "wall cost basis",
    )
    require_exact_fields(
        require_object(result["comparison"], "prior comparison"),
        frozenset({"path", "byte_count", "sha256"}),
        "prior comparison",
    )
    ordinals = require_array(result["run_ordinals"], "completed cost ordinals")
    checked = [require_integer(value, 0, 4095, "completed cost ordinal") for value in ordinals]
    if not checked or checked != sorted(set(checked)):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "cost ordinals must be nonempty, sorted and unique"
        )
    require_integer(
        result["projected_minimum_wall_ns"], 1, (1 << 63) - 1, "measured-only projection"
    )
    return result


def _document(root: Path, reference: JsonValue) -> JsonObject:
    return parse_json_bytes(
        authenticated_reference(root, require_object(reference, "cost reference")),
        "replayed cost evidence",
        document_kind="comparison_run",
    )


def _completion(reference: JsonObject) -> Path:
    path = Path(validate_relative_path(require_string(reference["path"], "cost path"), "cost path"))
    if (
        len(path.parts) != _COMPLETION_PATH_PARTS
        or path.parts[0] != "comparisons"
        or path.name != "complete.json"
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "cost basis must name a retained comparison completion"
        )
    return path


def _require_same_work(declaration: JsonObject, previous: JsonObject) -> None:
    current = require_object(declaration["contract"], "current contract")
    old = require_object(previous["contract"], "prior contract")
    if any(
        old[key] != current[key]
        for key in (
            "decision_digests",
            "measurement_parameters",
            "operation",
            "phase_id",
            "profile_id",
            "requested_execution",
        )
    ):
        raise BenchmarkError("BENCH_TUNING_BUDGET", "prior workload/route/numerical law differs")
    old_profile = require_object(old["training_profile"], "prior workload")
    profile = require_object(current["training_profile"], "current workload")
    if any(old_profile[key] != profile[key] for key in ("byte_count", "sha256")):
        raise BenchmarkError("BENCH_TUNING_BUDGET", "prior model/batch/data/options differ")
    for label in _ARMS:
        arm = require_object(require_object(declaration["arms"], "arms")[label], "current arm")
        prior = require_object(require_object(previous["arms"], "prior arms")[label], "prior arm")
        if any(
            arm[key] != prior[key] for key in ("source", "engine_identity", "executable_sha256")
        ):
            raise BenchmarkError("BENCH_TUNING_BUDGET", "prior measured build differs")
    config, old_config = (
        require_object(value["tuning"], "tuning") for value in (declaration, previous)
    )
    if any(
        config[key] != old_config[key]
        for key in ("transport", "fixed_work_count", "warmup", "one_step_check")
    ):
        raise BenchmarkError("BENCH_TUNING_BUDGET", "prior ordinary work differs")


def _measured_projection(
    root: Path, terminal: JsonObject, ordinals: list[JsonValue], config: JsonObject
) -> int:
    references = require_array(terminal["runs"], "prior runs")
    pilot: dict[str, list[int]] = {label: [] for label in _ARMS}
    calibrations: dict[str, list[int]] = {label: [] for label in _ARMS}
    pilot_ordinals: set[int] = set()
    for value in ordinals:
        index = require_integer(value, 0, len(references) - 1, "existing completed ordinal")
        run = _document(root, references[index])
        context = raw_tuning_context(require_object(run["raw"], "prior raw"))
        if (
            run["ordinal"] != index
            or context["ordinal"] != index
            or context["stage"] not in {"pilot", "warm_calibration"}
        ):
            raise BenchmarkError(
                "BENCH_TUNING_BUDGET",
                "cost ordinal is not a completed calibration/pilot invocation",
            )
        tuning = require_object(
            require_object(run["report"], "prior report")["tuning"], "prior tuning"
        )
        if tuning["fitness_complaints"]:
            raise BenchmarkError("BENCH_TUNING_BUDGET", "cost invocation has machine complaints")
        started = require_integer(run["started_ns"], 1, (1 << 63) - 1, "prior start")
        wall = (
            require_integer(run["finished_ns"], started + 1, (1 << 63) - 1, "prior finish")
            - started
        )
        target = pilot if context["stage"] == "pilot" else calibrations
        label = require_string(context["label"], "cost arm")
        if label not in target:
            raise BenchmarkError("BENCH_TUNING_BUDGET", "unknown cost arm")
        target[label].append(wall)
        if context["stage"] == "pilot":
            pilot_ordinals.add(index)
    expected_calibrations = 1 if config["transport"] == "ordinary_session" else 0
    if any(
        len(pilot[label]) < _ARM_MEMBERS_PER_BLOCK
        or len(calibrations[label]) != expected_calibrations
        for label in _ARMS
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "cost basis omits an arm's pilot or full calibration"
        )
    offset = 2 * expected_calibrations
    for ordinal in pilot_ordinals:
        block_start = offset + ((ordinal - offset) // 4) * 4
        if not set(range(block_start, block_start + 4)) <= pilot_ordinals:
            raise BenchmarkError(
                "BENCH_TUNING_BUDGET", "cost basis names an incomplete pilot ABBA block"
            )
    # Measured-only admission: actual calibrations plus MINIMUM pilot and four score blocks.
    # ABBA contributes TWO invocations of each arm per block. No memory cost/bound, declared
    # inflated minimum, or subtraction may make an extension eligible .
    calibration_wall = sum(sum(values) for values in calibrations.values())
    block_wall = 2 * sum(max(values) for values in pilot.values())
    return calibration_wall + (MINIMUM_PILOT_BLOCKS + MINIMUM_SCORED_BLOCKS) * block_wall


def _measured_memory_cost(root: Path, terminal: JsonObject) -> int | None:
    values: dict[str, int] = {}
    for reference in require_array(terminal["runs"], "prior runs"):
        run = _document(root, reference)
        raw = require_object(run["raw"], "prior raw")
        context = raw_tuning_context(raw)
        if context["stage"] != "arm_memory":
            continue
        memory = require_object(raw["memory_run"], "prior memory")
        if memory["status"] != "succeeded":
            continue
        label = require_string(context["label"], "memory arm")
        if label in values:
            raise BenchmarkError("BENCH_TUNING_BUDGET", "prior memory arm duplicated")
        begin = require_integer(run["started_ns"], 1, (1 << 63) - 1, "memory start")
        values[label] = (
            require_integer(run["finished_ns"], begin + 1, (1 << 63) - 1, "memory finish") - begin
        )
    return max(values.values()) if set(values) == set(_ARMS) else None


def verify_wall_basis(
    root: Path, declaration: JsonObject, *, replay: Callable[[Path], JsonObject]
) -> JsonObject | None:
    """Authenticate once at the comparison boundary, never per scored invocation."""
    config = require_object(declaration["tuning"], "tuning")
    basis = wall_budget_basis(config)
    if basis is None:
        return None
    reference = require_object(basis["comparison"], "prior comparison")
    path = _completion(reference)
    terminal = _document(root, reference)
    previous = _document(root, terminal["declaration"])
    report = replay(root / path.parent)
    if (
        report.get("mode") != "tuning_v1"
        or report["declaration"] != terminal["declaration"]
        or report["runs"] != terminal["runs"]
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "cost basis is not the replayed current comparison"
        )
    if require_object(report["result"], "prior result")["fitness_checks_passed"] is not True:
        raise BenchmarkError("BENCH_TUNING_BUDGET", "cost comparison has machine complaints")
    failure = report["failure"]
    if failure is not None and require_object(failure, "prior failure")["error_code"] not in {
        "BENCH_TUNING_WALL",
        "BENCH_TUNING_BUDGET",
    }:
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "hard failed comparison cannot justify a budget"
        )
    _require_same_work(declaration, previous)
    projected = _measured_projection(
        root, terminal, require_array(basis["run_ordinals"], "cost ordinals"), config
    )
    wall = (
        require_integer(config["wall_budget_seconds"], 1, MAXIMUM_WALL_SECONDS, "wall cap")
        * _NS_PER_SECOND
    )
    if projected != basis["projected_minimum_wall_ns"] or projected > wall:
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "measured projection differs or exceeds its own cap"
        )
    if (
        wall > DEFAULT_WALL_SECONDS * _NS_PER_SECOND
        and projected <= DEFAULT_WALL_SECONDS * _NS_PER_SECOND
    ):
        raise BenchmarkError("BENCH_TUNING_BUDGET", "measured-only projection fits the default cap")
    return {
        "comparison": reference,
        "run_ordinals": basis["run_ordinals"],
        "projected_minimum_wall_ns": projected,
        "memory_run_wall_ns": _measured_memory_cost(root, terminal),
    }
