"""Authenticate the fresh pilot, immutable freeze and complete score closure."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..adaptive.adaptive_parameters import maximum_workload_steps
from ..comparison.comparison_inputs import COMPARISON_SCHEMA, comparison_failure_evidence
from ..comparison.comparison_statistics import ARM_ORDER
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
)
from ..runtime.route_inputs import authenticated_reference
from .tuning_budget import verify_wall_basis
from .tuning_comparison import run_warm_stability
from .tuning_history import raw_tuning_context, verify_selection_history
from .tuning_judgement import retained_judgement
from .tuning_one_step import one_step_warning
from .tuning_parameters import ARM_MEMORY_RUN_COUNT, validate_tuning_declaration
from .tuning_plan import common_warm_work, comparison_result, invocation_context, pilot_freeze


def _document(root: Path, reference: JsonValue) -> JsonObject:
    return parse_json_bytes(
        authenticated_reference(root, require_object(reference, "artifact")),
        "tuning evidence",
        document_kind="comparison_run",
    )


def tuning_comparison_report(
    root: Path,
    directory: Path,
    terminal: JsonObject,
    verify_run: Callable[..., JsonObject],
    replay_prior: Callable[[Path], JsonObject],
) -> JsonObject:
    require_exact_fields(
        terminal,
        frozenset(
            {
                "declaration",
                "runs",
                "tuning_freeze",
                "result",
                "failure",
                "started_ns",
                "finished_ns",
            }
        ),
        "tuning completion",
    )
    declaration = _document(root, terminal["declaration"])
    config = _declaration(root, directory, declaration, replay_prior)
    verify_selection_history(root, declaration, replay_prior)
    started = require_integer(terminal["started_ns"], 1, (1 << 63) - 1, "comparison start")
    finished = require_integer(terminal["finished_ns"], started, (1 << 63) - 1, "comparison finish")
    deadline = started + int(str(config["wall_budget_seconds"])) * 1_000_000_000
    runs = _runs(root, terminal, declaration, verify_run, interval=(started, finished))
    freeze = (
        _document(root, terminal["tuning_freeze"])
        if terminal["tuning_freeze"] is not None
        else None
    )
    _procedure(declaration, runs, freeze, (started, deadline), references=terminal["runs"])
    failure = terminal["failure"]
    if failure is not None:
        row = require_object(failure, "failure")
        require_exact_fields(row, frozenset({"error_code", "message", "attempts"}), "failure")
        attempts = comparison_failure_evidence(root, str(declaration["comparison_id"]))
        if row["attempts"] != attempts:
            raise BenchmarkError("BENCH_TUNING_REPLAY", "terminal failure evidence differs")
    result = comparison_result(runs, freeze, failure is not None)
    if terminal["result"] != result:
        raise BenchmarkError("BENCH_TUNING_REPLAY", "computed paired result differs")
    if failure is None and (freeze is None or result["complete_frozen_score"] is not True):
        raise BenchmarkError("BENCH_TUNING_REPLAY", "success omitted a declared score")
    return {
        "kind": "comparison",
        "mode": "tuning_v1",
        "comparison_id": declaration["comparison_id"],
        "publication_eligible": False,
        "measurement_claim": "none",
        "declaration": terminal["declaration"],
        "runs": terminal["runs"],
        "tuning_freeze": terminal["tuning_freeze"],
        "result": result,
        "failure": failure,
        "wall_elapsed_ns": finished - started,
        "transport": config["transport"],
        "correctness": {
            "status": "not_verified",
            "reason": "authenticated_matching_evidence_not_bound",
        },
        "one_step_check": one_step_warning(runs, config["one_step_check"] is True),
        "engineering_judgement": retained_judgement(root, directory, result),
    }


def _declaration(
    root: Path,
    directory: Path,
    declaration: JsonObject,
    replay_prior: Callable[[Path], JsonObject],
) -> JsonObject:
    require_exact_fields(
        declaration,
        frozenset(
            {
                "schema",
                "block_budget",
                "arms",
                "contract",
                "lock_identity",
                "publication_eligible",
                "comparison_id",
                "measurement_lock",
                "tuning",
                "tuning_declaration",
                "wall_budget_evidence",
            }
        ),
        "tuning declaration",
    )
    if (
        declaration["schema"] != COMPARISON_SCHEMA
        or declaration["publication_eligible"] is not False
        or declaration["block_budget"] is not None
        or declaration["comparison_id"] != directory.name
    ):
        raise BenchmarkError("BENCH_TUNING_REPLAY", "declaration changed its closed mode")
    contract = require_object(declaration["contract"], "contract")
    config = validate_tuning_declaration(
        declaration["tuning"],
        maximum_workload_steps(require_object(contract["measurement_parameters"], "parameters")),
    )
    if _document(root, declaration["tuning_declaration"]) != config:
        raise BenchmarkError("BENCH_TUNING_REPLAY", "original configuration differs")
    if declaration["wall_budget_evidence"] != verify_wall_basis(
        root, declaration, replay=replay_prior
    ):
        raise BenchmarkError("BENCH_TUNING_BUDGET", "retained cost admission differs from replay")
    arms = require_object(declaration["arms"], "arms")
    require_exact_fields(arms, frozenset({"baseline", "change"}), "arms")
    for value in arms.values():
        require_exact_fields(
            require_object(value, "arm"),
            frozenset(
                {"repository_root", "source", "plan", "executable_sha256", "engine_identity"}
            ),
            "arm",
        )
    if config["purpose"] == "before" and any(
        require_object(arms["baseline"], "baseline")[name]
        != require_object(arms["change"], "change")[name]
        for name in ("engine_identity", "source")
    ):
        raise BenchmarkError("BENCH_TUNING_BEFORE", "A/A changed its engine bytes")
    if (
        require_object(declaration["measurement_lock"], "lock")["resolved_path"]
        != declaration["lock_identity"]
    ):
        raise BenchmarkError("BENCH_TUNING_LOCK", "continuous lock identity differs")
    return config


def _runs(
    root: Path,
    terminal: JsonObject,
    declaration: JsonObject,
    verify_run: Callable[..., JsonObject],
    *,
    interval: tuple[int, int],
) -> list[JsonObject]:
    result: list[JsonObject] = []
    jobs: set[str] = set()
    identities: dict[str, JsonValue] = {}
    previous, finished = interval
    for ordinal, value in enumerate(require_array(terminal["runs"], "runs")):
        run = _document(root, value)
        context = raw_tuning_context(require_object(run["raw"], "raw"))
        label = require_string(context["label"], "label")
        report = verify_run(root, run, declaration, ordinal, expected_label=label)
        begin = require_integer(run["started_ns"], previous, finished, "ordered run start")
        previous = require_integer(run["finished_ns"], begin, finished, "ordered run finish")
        job = str(require_object(run["raw"], "raw")["job_id"])
        identity = report["route_identity"]
        if job in jobs or (label in identities and identities[label] != identity):
            raise BenchmarkError("BENCH_TUNING_REUSE", "reused job or changed arm identity")
        jobs.add(job)
        identities[label] = identity
        result.append(run)
    return result


def _procedure(
    declaration: JsonObject,
    runs: list[JsonObject],
    freeze: JsonObject | None,
    interval: tuple[int, int],
    *,
    references: JsonValue,
) -> None:
    started, deadline = interval
    config = require_object(declaration["tuning"], "tuning")
    calibration_count = 2 if config["transport"] == "ordinary_session" else 0
    pilot_count = int(str(config["pilot_block_count"])) * 4
    warm = 0
    if calibration_count and len(runs) >= calibration_count:
        try:
            warm = common_warm_work([run_warm_stability(run) for run in runs[:2]])
        except BenchmarkError:
            if len(runs) > calibration_count:
                raise
    _verify_stage_order(declaration, runs, warm, deadline, freeze)
    if freeze is not None:
        _verify_frozen_score(declaration, runs, freeze, (started, warm), references)
    elif len(runs) > calibration_count + pilot_count:
        raise BenchmarkError("BENCH_TUNING_REPLAY", "score has no immutable pilot freeze")


def _verify_stage_order(
    declaration: JsonObject,
    runs: list[JsonObject],
    warm: int,
    deadline: int,
    freeze: JsonObject | None,
) -> None:
    config = require_object(declaration["tuning"], "tuning")
    calibration_count = 2 if config["transport"] == "ordinary_session" else 0
    pilot_count = int(str(config["pilot_block_count"])) * 4
    score_count = (
        int(str(require_object(freeze["plan"], "plan")["scored_block_count"])) * 4 if freeze else 0
    )
    for ordinal, run in enumerate(runs):
        if ordinal < calibration_count:
            stage, label, expected_warm = "warm_calibration", ("baseline", "change")[ordinal], 0
        elif ordinal >= calibration_count + pilot_count + score_count:
            memory_index = ordinal - calibration_count - pilot_count - score_count
            if freeze is None or memory_index >= ARM_MEMORY_RUN_COUNT:
                raise BenchmarkError("BENCH_TUNING_ORDER", "arm memory exceeds the frozen score")
            stage, label, expected_warm = "arm_memory", ("baseline", "change")[memory_index], warm
        else:
            offset = ordinal - calibration_count
            stage, label, expected_warm = (
                "pilot" if offset < pilot_count else "score",
                ARM_ORDER[offset % 4],
                warm,
            )
        context = raw_tuning_context(require_object(run["raw"], "raw"))
        if context != invocation_context(
            declaration,
            (stage, ordinal, label),
            deadline,
            expected_warm,
        ):
            raise BenchmarkError("BENCH_TUNING_ORDER", "stage/ABBA/frozen context differs")


def _verify_frozen_score(
    declaration: JsonObject,
    runs: list[JsonObject],
    freeze: JsonObject,
    context: tuple[int, int],
    references: JsonValue,
) -> None:
    started, warm = context
    config = require_object(declaration["tuning"], "tuning")
    calibration_count = 2 if config["transport"] == "ordinary_session" else 0
    pilot_count = int(str(config["pilot_block_count"])) * 4
    pilot = runs[calibration_count : calibration_count + pilot_count]
    if len(pilot) != pilot_count:
        raise BenchmarkError("BENCH_TUNING_REPLAY", "freeze lacks its full pilot")
    expected = pilot_freeze(pilot, declaration, started, int(str(freeze["frozen_ns"])), warm)
    expected["pilot_runs"] = require_array(references, "runs")[: calibration_count + pilot_count]
    if expected != freeze:
        raise BenchmarkError("BENCH_TUNING_REPLAY", "frozen sample count differs from pilot")
    if int(str(freeze["frozen_ns"])) < int(str(pilot[-1]["finished_ns"])):
        raise BenchmarkError("BENCH_TUNING_REPLAY", "freeze precedes completed pilot")
    count = int(str(require_object(freeze["plan"], "plan")["scored_block_count"]))
    scored = runs[calibration_count + pilot_count : calibration_count + pilot_count + count * 4]
    if len(scored) > count * 4 or (
        scored and int(str(scored[0]["started_ns"])) < int(str(freeze["frozen_ns"]))
    ):
        raise BenchmarkError("BENCH_TUNING_REPLAY", "score exceeds or precedes freeze")
