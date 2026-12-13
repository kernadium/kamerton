"""One frozen paired plan and analysis shared by ordinary startup and warm transports."""

from __future__ import annotations

from ..comparison.comparison_statistics import RUNS_PER_BLOCK
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..machine.measurement_memory import ORDINARY_MEMORY_FAILURE_CODES
from ..repeatability.assessment import assess_tuning_runs, gate_tuning_result
from ..statistics import decimal_text, geometric_mean
from .tuning_history import raw_tuning_context
from .tuning_parameters import ARM_MEMORY_RUN_COUNT, MAXIMUM_SCORED_BLOCKS
from .tuning_statistics import (
    ScoredBlockBudget,
    abba_ratios,
    descriptive_before_time,
    freeze_scored_blocks,
    paired_interval,
)

_ARM_COUNT = 2


def invocation_context(
    declaration: JsonObject,
    position: tuple[str, int, str],
    deadline: int,
    warm: int,
) -> JsonObject:
    stage, ordinal, label = position
    config = require_object(declaration["tuning"], "tuning")
    count = require_integer(config["fixed_work_count"], 1, (1 << 53) - 1, "fixed work") + warm
    if stage == "warm_calibration":
        count = require_integer(
            require_object(config["warmup"], "warmup")["calibration_work_count"],
            1,
            4096,
            "calibration work",
        )
    first = (
        config["one_step_check"] is True
        and ordinal in (0, 1)
        and stage in {"warm_calibration", "pilot"}
    )
    supplemental = "deferred"
    if first:
        supplemental = "one_step_check"
    elif stage == "arm_memory":
        supplemental = "arm_peak_memory"
    return {
        "mode": "tuning_v1",
        "declaration": declaration,
        "stage": stage,
        "ordinal": ordinal,
        "label": label,
        "deadline_ns": deadline,
        "memory_work_count": 1 if first else count,
        "warm_work_count": warm,
        "supplemental_run": supplemental,
    }


def run_duration(run: JsonObject) -> int:
    tuning = require_object(require_object(run["report"], "report")["tuning"], "tuning report")
    return require_integer(tuning["duration_ns"], 1, (1 << 63) - 1, "external duration")


def common_warm_work(stabilities: list[JsonObject]) -> int:
    if len(stabilities) != _ARM_COUNT:
        raise BenchmarkError("BENCH_TUNING_WARM", "both arms require full-prefix calibration")
    first = [row["first_stable_work"] for row in stabilities]
    if any(value is None for value in first):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET", "no stable W within the finite calibration prefix"
        )
    warm = max(require_integer(value, 1, 4096, "first stable work") for value in first)
    # Complete finite prefixes permit a later common stable W, never a scored peek or extension.
    common: set[int] | None = None
    for row in stabilities:
        points = require_array(row["stable_work_counts"], "stable warm counts")
        valid = [require_integer(point, 1, 4096, "stable warm work") for point in points]
        stable = {point for point in valid if point >= warm}
        common = stable if common is None else common & stable
    if not common:
        raise BenchmarkError("BENCH_TUNING_BUDGET", "both arms are not stable at common W")
    return min(common)


def pilot_freeze(
    runs: list[JsonObject],
    declaration: JsonObject,
    started_ns: int,
    frozen_ns: int,
    warm: int,
) -> JsonObject:
    config = require_object(declaration["tuning"], "tuning")
    blocks = [runs[index : index + 4] for index in range(0, len(runs), 4)]
    evidence = declaration.get("wall_budget_evidence")
    historical_memory = (
        None
        if evidence is None
        else require_object(evidence, "cost evidence")["memory_run_wall_ns"]
    )
    if historical_memory is None:
        # This is a conservative PLANNING bound, not a memory measurement.
        per_arm_memory = 2 * max(
            int(str(run["finished_ns"])) - int(str(run["started_ns"])) for run in runs
        )
        reserve_basis = "planning_bound_twice_largest_pilot_invocation_wall"
    else:
        per_arm_memory = require_integer(
            historical_memory,
            1,
            (1 << 63) - 1,
            "historical memory run wall",
        )
        reserve_basis = "replay_authenticated_historical_memory_run"
    memory_reserve = per_arm_memory * ARM_MEMORY_RUN_COUNT
    plan = freeze_scored_blocks(
        [run_duration(run) for run in runs],
        [int(str(block[-1]["finished_ns"])) - int(str(block[0]["started_ns"])) for block in blocks],
        budget=ScoredBlockBudget(
            elapsed_ns=frozen_ns - started_ns,
            wall_seconds=int(str(config["wall_budget_seconds"])),
            minimum_blocks=int(str(config["minimum_scored_blocks"])),
            reserved_memory_ns=memory_reserve,
        ),
    )
    plan["memory_reserve"] = {
        "basis": reserve_basis,
        "per_arm_wall_ns": per_arm_memory,
        "arm_count": ARM_MEMORY_RUN_COUNT,
        "total_wall_ns": memory_reserve,
    }
    plan["scored_block_count"] = min(int(str(plan["scored_block_count"])), MAXIMUM_SCORED_BLOCKS)
    plan["planning_target_fits_budget"] = int(str(plan["scored_block_count"])) >= int(
        str(plan["required_block_count_estimate"])
    )
    return {
        "plan": plan,
        "started_ns": started_ns,
        "frozen_ns": frozen_ns,
        "common_warm_work": warm,
    }


def comparison_result(
    runs: list[JsonObject], freeze: JsonObject | None, failure: bool
) -> JsonObject:
    scored = [run for run in runs if _stage(run) == "score"]
    memory = arm_memory_results(runs)
    planned = (
        int(str(require_object(freeze["plan"], "plan")["scored_block_count"])) if freeze else 0
    )
    complete = (
        not failure
        and planned >= RUNS_PER_BLOCK
        and len(scored) == planned * RUNS_PER_BLOCK
        and all(
            require_object(row, "arm memory")["status"] != "not_measured" for row in memory.values()
        )
    )
    fit = all(
        not require_object(require_object(run["report"], "report")["tuning"], "tuning")[
            "fitness_complaints"
        ]
        for run in runs
    )
    whole = scored[: len(scored) // 4 * 4]
    result: JsonObject = {
        "direction": "inconclusive",
        "complete_frozen_score": complete,
        "fitness_checks_passed": fit,
        "failure": failure,
        "publication_eligible": False,
        "baseline_subtracted": False,
        "scored_run_count": len(scored),
        "change_over_baseline": None,
        "observed_gain": None,
        "paired_95_interval": None,
        "interval_status": "not_assessed",
        "interval_reason": "fewer_than_two_complete_scored_blocks",
        "within_three_percent_margin": None,
        "arm_peak_memory": memory,
        "repeatability": assess_tuning_runs(scored),
        "repeatability_fix_required": False,
    }
    if len(whole) >= _ARM_COUNT * RUNS_PER_BLOCK:
        result.update(paired_interval([run_duration(run) for run in whole], complete=complete))
        result.update(interval_status="observed", interval_reason=None)
        if not fit:
            result["direction"] = "inconclusive"
        result["within_three_percent_margin"] = (
            bool(result["within_three_percent_margin"]) and complete and fit
        )
    if whole:
        if len(whole) < _ARM_COUNT * RUNS_PER_BLOCK:
            ratio = geometric_mean(abba_ratios([run_duration(run) for run in whole]))
            result.update(
                change_over_baseline=decimal_text(ratio), observed_gain=decimal_text(1 - ratio)
            )
        context = raw_tuning_context(require_object(whole[0]["raw"], "raw"))
        count = require_object(
            require_object(context["declaration"], "declaration")["tuning"], "tuning"
        )["fixed_work_count"]
        before = descriptive_before_time([run_duration(run) for run in whole], int(str(count)))
        before["scope"] = require_object(
            require_object(whole[0]["report"], "report")["tuning"], "tuning"
        )["scope"]
        result["fresh_before_time"] = before
    return gate_tuning_result(result)


def arm_memory_results(runs: list[JsonObject]) -> JsonObject:
    """Only explicitly scheduled post-score runs are peak attempts, never one-step checks."""
    result: JsonObject = {label: {"status": "not_measured"} for label in ("baseline", "change")}
    for run in runs:
        raw = require_object(run["raw"], "raw")
        context = raw_tuning_context(raw)
        if context["supplemental_run"] != "arm_peak_memory":
            continue
        label = str(context["label"])
        if require_object(result[label], "arm memory")["status"] != "not_measured":
            raise BenchmarkError("BENCH_TUNING_MEMORY", "duplicate arm peak-memory attempt")
        memory = require_object(raw["memory_run"], "memory run")
        status = require_string(memory["status"], "memory outcome")
        if status not in {"succeeded", "failed"}:
            raise BenchmarkError("BENCH_TUNING_MEMORY", "unknown memory outcome")
        if status == "failed":
            error = require_object(memory["error"], "ordinary memory failure")
            if (
                require_string(error["code"], "memory failure code")
                not in ORDINARY_MEMORY_FAILURE_CODES
            ):
                raise BenchmarkError(
                    "BENCH_TUNING_MEMORY", "hard failure is not memory unavailability"
                )
        result[label] = {
            "status": "succeeded" if memory["status"] == "succeeded" else "unavailable",
            "ordinal": run["ordinal"],
            "bundle": run["bundle"],
            "step_count": memory["step_count"],
            **({"reason": memory["error"]} if memory["status"] != "succeeded" else {}),
        }
    return result


def _stage(run: JsonObject) -> str:
    return str(raw_tuning_context(require_object(run["raw"], "raw"))["stage"])
