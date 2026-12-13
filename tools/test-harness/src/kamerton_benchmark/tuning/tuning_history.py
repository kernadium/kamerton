"""Replay retained selection history; old times never become a newly measured arm."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
    validate_relative_path,
)
from ..runtime.route_inputs import authenticated_reference

_COMPLETION_PATH_PARTS = 3


def raw_tuning_context(raw: JsonObject) -> JsonObject:
    """Read the one retained tuning projection, without defaulting or translating its fields."""
    return require_object(require_object(raw["tuning"], "tuning")["context"], "context")


def _document(root: Path, value: JsonObject) -> JsonObject:
    payload = authenticated_reference(root, value)
    result = parse_json_bytes(
        payload, "retained selection evidence", document_kind="comparison_run"
    )
    if canonical_json_bytes(result) != payload:
        raise BenchmarkError("BENCH_TUNING_HISTORY", "selection evidence is not canonical")
    return result


def _arm(declaration: JsonObject, label: str) -> JsonObject:
    return require_object(require_object(declaration["arms"], "arms")[label], "arm")


def _same_arm(left: JsonObject, right: JsonObject) -> bool:
    return all(left[name] == right[name] for name in ("source", "engine_identity"))


def _history_reference(value: JsonObject, seen: set[str]) -> Path:
    relative = validate_relative_path(require_string(value["path"], "selection path"), "selection")
    path = Path(relative)
    if (
        len(path.parts) != _COMPLETION_PATH_PARTS
        or path.parts[0] != "comparisons"
        or path.name != "complete.json"
        or relative in seen
    ):
        raise BenchmarkError(
            "BENCH_TUNING_HISTORY", "history needs unique retained comparison completions"
        )
    seen.add(relative)
    return path


def _checked_result(declaration: JsonObject, prior: JsonObject, report: JsonObject) -> JsonObject:
    if prior["contract"] != declaration["contract"] or report.get("mode") != "tuning_v1":
        raise BenchmarkError(
            "BENCH_TUNING_HISTORY", "history changes workload, route or numerical law"
        )
    result = require_object(report["result"], "prior result")
    if result["complete_frozen_score"] is not True or result["fitness_checks_passed"] is not True:
        raise BenchmarkError("BENCH_TUNING_HISTORY", "history lacks its complete fit paired score")
    return result


def verify_selection_history(
    root: Path,
    declaration: JsonObject,
    replay: Callable[[Path], JsonObject],
) -> None:
    config = require_object(declaration["tuning"], "tuning")
    if config["purpose"] == "before":
        return
    before = kept_baseline = False
    finalists: list[int] = []
    seen: set[str] = set()
    for value in require_array(config["selection_history"], "selection history"):
        reference = require_object(value, "selection reference")
        path = _history_reference(reference, seen)
        terminal = _document(root, reference)
        prior = _document(root, require_object(terminal["declaration"], "prior declaration"))
        report = replay(root / path.parent)
        result = _checked_result(declaration, prior, report)
        purpose = require_object(prior["tuning"], "prior tuning")["purpose"]
        if purpose == "before":
            before |= config["baseline_selection"] == "current_best" or _same_arm(
                _arm(prior, "baseline"), _arm(declaration, "baseline")
            )
        judgement_reference = report.get("engineering_judgement")
        if judgement_reference is not None:
            judgement = _document(root, require_object(judgement_reference, "judgement"))
            if require_object(judgement["judgement"], "judgement")["action"] == "keep":
                kept_baseline |= _same_arm(_arm(prior, "change"), _arm(declaration, "baseline"))
                if purpose == "screen" and _same_arm(
                    _arm(prior, "change"), _arm(declaration, "change")
                ):
                    finalists.append(int(str(result["block_count"])))
    if not before or (config["baseline_selection"] == "current_best" and not kept_baseline):
        raise BenchmarkError(
            "BENCH_TUNING_HISTORY", "missing measured before or recorded current-best selection"
        )
    if config["purpose"] == "confirm" and (
        not finalists or int(str(config["minimum_scored_blocks"])) <= max(finalists)
    ):
        raise BenchmarkError(
            "BENCH_TUNING_HISTORY",
            "finalist needs selected history and a fresh larger predeclared score",
        )
