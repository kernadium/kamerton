"""Pure deterministic training-session policy, FINISH growth reporting, and repeatability rules."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, cast

from ..comparison.trained_weights import TRAINED_WEIGHTS_LABEL
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..statistics import decimal_text, median, median_decimal
from ..time_budget.duration_schedule import session_interval_durations_ns
from ..time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    compute_warm_slowdown,
    evaluate_warm_stop,
)
from .parameters import (
    MAXIMUM_WARM_ROUNDS,
    PRECISION_RATIO_MAX,
    TRAIN_SESSION_SAFETY_BOUND,
    TrainTimeBudget,
    scored_work_limit,
)

type TrainStage = Literal["calibration", "finish_reference", "score", "correctness"]
type TrainPhase = Literal["ramp", "warm", "calibration", "measured", "correctness"]

_TWO = 2


@dataclass(frozen=True, slots=True)
class TrainExchange:
    """One acknowledged RUN in a training session."""

    phase: TrainPhase
    work: int
    duration_ns: int


@dataclass(frozen=True, slots=True)
class TrainSessionLimits:
    """Retained allowance and cumulative scored-RUN nanoseconds from earlier starts."""

    allowance: int
    prior_scored_run_ns: int


def warm_rounds(history: list[TrainExchange], round_target_ns: int) -> list[int]:
    """Return equal-W warm-round durations (first ramp reaching target plus warm RUNs)."""
    return [
        item.duration_ns
        for item in history
        if item.phase == "warm" or (item.phase == "ramp" and item.duration_ns >= round_target_ns)
    ]


def warm_stop(rounds_ns: list[int], warm_time_ns: int, budget: TrainTimeBudget) -> str | None:
    """Stop calibration warm-up on stability, warm_time_cap, or after min_warm_rounds."""
    return evaluate_warm_stop(rounds_ns, warm_time_ns, budget)


def warm_slowdown(rounds_ns: list[int], budget: TrainTimeBudget) -> JsonObject | None:
    """Flag when the last-3 warm median exceeds slowdown_ratio times the minimum prior round."""
    return compute_warm_slowdown(
        rounds_ns, budget.stable_last, budget.slowdown_ratio, format_median=decimal_text
    )


@dataclass(frozen=True, slots=True)
class TrainSessionPlan:
    """Next RUN selection from retained history only; shared identically by live run and replay."""

    stage: TrainStage
    budget: TrainTimeBudget
    round_work: int | None = None
    warm_round_count: int | None = None
    measured_work: int | None = None
    measured_intervals: int = 1

    def next_run(self, history: list[TrainExchange]) -> tuple[TrainPhase, int] | None:
        if self.stage == "correctness":
            return None if history else ("correctness", 1)
        if self.stage == "finish_reference":
            count = require_integer(
                self.measured_work or 1, 1, TRAIN_SESSION_SAFETY_BOUND, "reference work"
            )
            return None if history else ("measured", count)
        if self.stage == "score":
            return self._next_scored(history)
        return self._next_calibration(history)

    def _next_scored(self, history: list[TrainExchange]) -> tuple[TrainPhase, int] | None:
        round_work = require_integer(self.round_work, 1, TRAIN_SESSION_SAFETY_BOUND, "W")
        warm_count = require_integer(self.warm_round_count, 1, MAXIMUM_WARM_ROUNDS, "R_warm")
        measured = require_integer(self.measured_work, 1, TRAIN_SESSION_SAFETY_BOUND, "N")
        measured_done = sum(1 for item in history if item.phase == "measured")
        if measured_done >= self.measured_intervals:
            return None
        if measured_done > 0:
            return ("measured", measured)
        warm_done = sum(1 for item in history if item.phase == "warm")
        warm_time_ns = sum(item.duration_ns for item in history if item.phase == "warm")
        if warm_done < warm_count and warm_time_ns < self.budget.warm_time_cap_ns:
            return ("warm", round_work)
        return ("measured", measured)

    def _next_calibration(self, history: list[TrainExchange]) -> tuple[TrainPhase, int] | None:
        if not history:
            return ("ramp", 1)
        last = history[-1]
        if last.phase == "ramp":
            if last.duration_ns < self.budget.round_target_ns:
                return ("ramp", min(last.work * _TWO, TRAIN_SESSION_SAFETY_BOUND))
            return self._after_warm_round(history, last.work)
        if last.phase == "warm":
            return self._after_warm_round(history, last.work)
        if last.duration_ns >= self.budget.target_duration_ns:
            return None
        return ("calibration", min(last.work * _TWO, TRAIN_SESSION_SAFETY_BOUND))

    def _after_warm_round(
        self, history: list[TrainExchange], round_work: int
    ) -> tuple[TrainPhase, int] | None:
        warm_time = sum(item.duration_ns for item in history)
        rounds = warm_rounds(history, self.budget.round_target_ns)
        if warm_stop(rounds, warm_time, self.budget) is None:
            return ("warm", round_work)
        if round_work == 1 and rounds and rounds[-1] >= self.budget.target_duration_ns:
            return None
        return ("calibration", round_work)


def train_policy_step(
    plan: TrainSessionPlan,
    history: list[TrainExchange],
    limits: TrainSessionLimits,
) -> tuple[TrainPhase, int] | str:
    """Select the next RUN or the stop reason; only scored measured RUNs spend the time cap."""
    proposal = plan.next_run(history)
    if proposal is None:
        return "policy_complete"
    phase, work = proposal
    if plan.stage == "score" and phase == "measured":
        session_scored_ns = sum(item.duration_ns for item in history if item.phase == "measured")
        if limits.prior_scored_run_ns + session_scored_ns >= plan.budget.scored_run_budget_ns:
            return "scored_run_budget_seconds"
    completed = sum(item.work for item in history)
    return (phase, work) if completed + work <= limits.allowance else "work_allowance"


def train_session_overrun(stop: str) -> str | None:
    """Only a session halted by the scored-RUN budget or point wall limit records an overrun."""
    return stop if stop in {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON} else None


def freeze_calibration(record: JsonObject, cycle_length: int) -> JsonObject | None:
    """Freeze {W, R_warm, N, L} from calibration, including slow W=1, N=1 steps."""
    round_work = record["warm_round_work_count"]
    if type(round_work) is not int or round_work < 1:
        return None
    rounds = require_array(record["warm_rounds_ns"], "warm_rounds_ns")
    warm_count = max(1, min(len(rounds), MAXIMUM_WARM_ROUNDS))
    calibrated = record["calibrated_work_count"]
    if type(calibrated) is not int or calibrated < 1:
        return None
    allowance = scored_work_limit(round_work, warm_count, calibrated, cycle_length)
    return {"W": round_work, "R_warm": warm_count, "N": calibrated, "L": allowance}


def _finish_reference_observation(
    finish_reference: JsonObject, measured_count: int
) -> tuple[int, int]:
    ref_sample = require_object(finish_reference["sample"], "finish reference sample")
    ref_rec = require_object(ref_sample["session_time_budget"], "finish reference record")
    ref_work = require_integer(
        ref_rec["completed_total_work"], 1, TRAIN_SESSION_SAFETY_BOUND, "finish reference work"
    )
    if ref_work >= measured_count:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY",
            "finish_reference completed work must be strictly less than N",
        )
    ref_duration = require_integer(
        ref_rec["finish_duration_ns"], 1, (1 << 63) - 1, "finish reference duration"
    )
    return ref_work, ref_duration


@dataclass(frozen=True, slots=True)
class _ScoredFinishSummary:
    minimum_ns: int
    median_ns: Decimal
    maximum_ns: int
    measured_median_ns: Decimal | None


def check_finish_growth(
    frozen: JsonObject | None,
    finish_reference: JsonObject | None,
    scored_records: list[JsonObject],
) -> JsonObject:
    """Report FINISH growth ratio: (min(scored FINISH) - ref FINISH) / median(scored RUN)."""
    scored_finish = [int(str(rec["finish_duration_ns"])) for rec in scored_records]
    scored_measured = [
        duration for rec in scored_records for duration in session_interval_durations_ns(rec)
    ]
    if frozen is None or not scored_finish:
        return _finish_growth_record(
            status="not_assessed",
            scored_work=None if frozen is None else int(str(frozen["N"])),
        )
    measured_count = int(str(frozen["N"]))
    summary = _ScoredFinishSummary(
        minimum_ns=min(scored_finish),
        median_ns=median(scored_finish),
        maximum_ns=max(scored_finish),
        measured_median_ns=median(scored_measured) if scored_measured else None,
    )
    if measured_count == 1:
        return _finish_growth_record(
            status="not_applicable_single_step",
            scored_work=1,
            summary=summary,
        )
    if (
        finish_reference is None
        or summary.measured_median_ns is None
        or summary.measured_median_ns <= 0
    ):
        return _finish_growth_record(
            status="not_assessed",
            scored_work=measured_count,
            summary=summary,
        )
    ref_work, ref_duration = _finish_reference_observation(finish_reference, measured_count)
    excess_ns = summary.minimum_ns - ref_duration
    ratio = Decimal(excess_ns) / summary.measured_median_ns
    return {
        "status": "observed",
        "reference_work_count": ref_work,
        "reference_finish_duration_ns": ref_duration,
        "scored_work_count": measured_count,
        "scored_finish_minimum_ns": summary.minimum_ns,
        "scored_finish_median_ns": decimal_text(summary.median_ns),
        "scored_finish_maximum_ns": summary.maximum_ns,
        "scored_measured_median_ns": decimal_text(summary.measured_median_ns),
        "excess_ns": excess_ns,
        "finish_growth_ratio": decimal_text(ratio),
    }


def _finish_growth_record(
    *,
    status: str,
    scored_work: int | None,
    summary: _ScoredFinishSummary | None = None,
) -> JsonObject:
    return {
        "status": status,
        "reference_work_count": None,
        "reference_finish_duration_ns": None,
        "scored_work_count": scored_work,
        "scored_finish_minimum_ns": None if summary is None else summary.minimum_ns,
        "scored_finish_median_ns": None if summary is None else decimal_text(summary.median_ns),
        "scored_finish_maximum_ns": None if summary is None else summary.maximum_ns,
        "scored_measured_median_ns": (
            None
            if summary is None or summary.measured_median_ns is None
            else decimal_text(summary.measured_median_ns)
        ),
        "excess_ns": None,
        "finish_growth_ratio": None,
    }


def assess_train_repeatability(
    scored_records: list[JsonObject], *, declared_repeatable: bool, weights_only: bool = False
) -> JsonObject:
    """Compare authenticated digests only across >=2 independent starts at equal completed steps."""
    key = "trained_weights_digest" if weights_only else "final_state_digest"
    digest_scope = "trained_weights_only" if weights_only else "final_state"
    digests: list[JsonValue] = [require_string(rec[key], key) for rec in scored_records]
    scope_field: JsonObject = (
        {"training_proof_scope": TRAINED_WEIGHTS_LABEL} if weights_only else {}
    )
    grouped: dict[int, list[str]] = {}
    for rec, digest in zip(scored_records, digests, strict=True):
        steps = require_integer(
            rec.get("completed_total_work"), 1, TRAIN_SESSION_SAFETY_BOUND, "completed_total_work"
        )
        grouped.setdefault(steps, []).append(str(digest))
    step_groups: list[JsonValue] = []
    comparable_start_count = 0
    mismatch = False
    for completed_steps, group_digests in sorted(grouped.items()):
        comparable = len(group_digests) >= _TWO
        group_match = len(set(group_digests)) <= 1
        if comparable:
            comparable_start_count += len(group_digests)
            if not group_match:
                mismatch = True
        step_groups.append(
            {
                "completed_total_work": completed_steps,
                "start_count": len(group_digests),
                "comparable": comparable,
                "all_match": group_match if comparable else None,
                key + "s": cast(list[JsonValue], list(group_digests)),
            }
        )
    if comparable_start_count < _TWO:
        comparison_status = "not_assessed"
        all_match: bool | None = None
    elif mismatch:
        comparison_status = "mismatch"
        all_match = False
    else:
        comparison_status = "matched"
        all_match = True
    return {
        "declared_repeatable": declared_repeatable,
        "digest_scope": digest_scope,
        key + "s": digests,
        **scope_field,
        "comparable_start_count": comparable_start_count,
        "comparison_status": comparison_status,
        "step_groups": step_groups,
        "all_match": all_match,
        "mismatch_observed": mismatch,
    }


def _precision_within_rule(timed: list[JsonObject]) -> bool:
    estimates: list[Decimal] = []
    for rec in timed:
        work = require_integer(
            rec["measured_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "measured work count"
        )
        estimates.extend(
            Decimal(duration) / Decimal(work) for duration in session_interval_durations_ns(rec)
        )
    ordered = sorted(estimates)
    center = median_decimal(ordered)
    if center <= 0 or any(value <= 0 for value in ordered):
        return False
    return (ordered[-1] - ordered[0]) / center <= Decimal(PRECISION_RATIO_MAX)


def _unqualified_scored_checks_failed(
    frozen: JsonObject,
    finish_growth: JsonObject,
    repeatability: JsonObject,
    timed: list[JsonObject],
) -> bool:
    measured_n = int(str(frozen["N"]))
    finish_bad = measured_n > 1 and finish_growth["status"] == "not_assessed"
    rep_bad = (
        repeatability["declared_repeatable"] is True and repeatability["mismatch_observed"] is True
    )
    return finish_bad or rep_bad or not _precision_within_rule(timed)


def train_point_outcome(
    metadata: JsonObject,
    finish_growth: JsonObject,
    repeatability: JsonObject,
    interval_count: int,
) -> str:
    """Derive exact MEAS-001 outcome: scored, scored_unqualified, outside limits, unmeasurable."""
    frozen = metadata["frozen"]
    if "intervals" not in metadata:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train_session metadata missing intervals")
    intervals = require_array(metadata["intervals"], "train session intervals")
    records = [
        require_object(
            require_object(require_object(item, "interval")["sample"], "sample")[
                "session_time_budget"
            ],
            "session record",
        )
        for item in intervals
    ]
    timed = [rec for rec in records if session_interval_durations_ns(rec)]
    timed_interval_count = sum(len(session_interval_durations_ns(rec)) for rec in timed)
    if frozen is None or not timed:
        return "unmeasurable_within_plan_limits"
    cal_rec = require_object(
        require_object(require_object(metadata["calibration"], "calibration")["sample"], "sample")[
            "session_time_budget"
        ],
        "calibration record",
    )
    overrun = any(rec["over_time_budget"] is not None for rec in [cal_rec, *records])
    if timed_interval_count < interval_count or metadata["limit_reason"] is not None or overrun:
        return "scored_outside_plan_limits"
    if _unqualified_scored_checks_failed(
        require_object(frozen, "frozen"), finish_growth, repeatability, timed
    ):
        return "scored_unqualified"
    warm_ok = cal_rec["warm_end"] == "stable" and all(
        rec["warm_stable"] is True and rec.get("warm_end") != "warm_time_cap" for rec in records
    )
    return "scored" if warm_ok else "scored_unqualified"
