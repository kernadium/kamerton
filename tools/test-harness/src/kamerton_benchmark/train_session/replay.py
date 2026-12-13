"""Hardware-free byte-exact replay of ordinary_train_session_completed_work_v1 bundles."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..comparison.trained_weights import TrainedWeightsProof, comparison_training_engine
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..machine.steady_step_memory import aggregate_session_memory
from ..measurement.measurement_admission import authenticated_route_repeatability
from ..publication.wall_observation import verify_session_load_sample
from ..repeatability.assessment import MINIMUM_INDEPENDENT_EXECUTIONS
from ..runtime.source_binding import source_projection
from ..time_budget.duration_schedule import session_interval_durations_ns
from ..time_budget.later_start_stop import verify_later_start_stop_metadata
from ..time_budget.time_budget_core import (
    LATER_START_FAILURE_REASONS,
    POINT_WALL_TIME_LIMIT_REASON,
)
from ..time_budget.time_budget_shared import verify_point_time_limits
from ..time_budget.train_sequence_inputs import training_input_summary
from .parameters import (
    TRAIN_SESSION_BASIS,
    TRAIN_SESSION_POLICY,
    TRAIN_SESSION_SAFETY_BOUND,
    TrainTimeBudget,
    scored_start_counts,
    train_session_observations,
    validate_train_session_parameters,
)
from .policy import (
    assess_train_repeatability,
    check_finish_growth,
    freeze_calibration,
    train_point_outcome,
)
from .session import is_gpu_execution, trace_steady_memory, verify_train_session_trace
from .step_safety import verify_point_wall_stop_metadata, verify_step_safety_stop_metadata

_METADATA_FIELDS = frozenset(
    {
        "policy",
        "outcome",
        "limit_reason",
        "training_inputs",
        "calibration",
        "finish_reference",
        "frozen",
        "intervals",
        "finish_growth_check",
        "repeatability_observation",
        "scored_set_started",
        "scope_sha256",
        "started_ns",
        "completed_ns",
    }
)
_INTERVAL_FIELDS = frozenset({"position", "counts", "sample", "before", "after"})
_CONTEXT_FIELDS = frozenset(
    {
        "kind",
        "policy",
        "stage",
        "ordinal",
        "source",
        "session_work_limit",
        "warm_round_work_count",
        "warm_round_count",
        "measured_work_count",
        "point_started_ns",
        "prior_scored_run_ns",
        "evidence_reserve",
    }
)
_SCORED_POINT_LIMITS = (
    frozenset(
        {
            "scored_run_budget_seconds",
            POINT_WALL_TIME_LIMIT_REASON,
            "retained_evidence",
            "step_safety_limit",
            "work_allowance",
        }
    )
    | LATER_START_FAILURE_REASONS
)


@dataclass(slots=True)
class _VerifiedSessions:
    """Keep the proof from the actual frame replay for each sample's artifact checks."""

    parameters: JsonObject
    comparison_engine: str | None
    declared_repeatable: bool
    weights: dict[Path, TrainedWeightsProof] = field(default_factory=dict)

    def repeatability(self, records: list[JsonObject]) -> JsonObject:
        return assess_train_repeatability(
            records,
            declared_repeatable=self.declared_repeatable,
            weights_only=self.comparison_engine is not None,
        )

    def record(self, directory: Path, trace: JsonObject) -> JsonObject:
        record, proof = verify_train_session_trace(
            directory, trace, self.parameters, selected_engine=self.comparison_engine
        )
        if proof is not None:
            self.weights[directory] = proof
        return record


@dataclass(slots=True)
class _ReplayedScored:
    records: list[JsonObject] = field(default_factory=list)
    memories: list[JsonObject] = field(default_factory=list)
    counts: list[JsonObject] = field(default_factory=list)
    scored_run_ns: int = 0


def train_session_positions(raw: JsonObject) -> list[tuple[JsonValue, JsonObject, int]]:
    """Enumerate every retained training session sample with its position and work limit."""
    parameters = require_object(raw["measurement_parameters"], "parameters")
    validate_train_session_parameters(parameters)
    metadata = require_object(raw["train_session"], "train_session")
    if raw["warmup"] or raw["pairs"] or raw["ipc_diagnostics"]:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "train session contains non-session observations"
        )
    if raw["report_kind"] == "correctness":
        samples = require_array(raw["correctness_samples"], "correctness_samples")
        if len(samples) != MINIMUM_INDEPENDENT_EXECUTIONS:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "two untimed training sessions required")
        return [
            (
                sample,
                {"stage": "correctness", "ordinal": index},
                require_integer(
                    require_object(require_object(sample, "sample")["session_context"], "context")[
                        "session_work_limit"
                    ],
                    1,
                    TRAIN_SESSION_SAFETY_BOUND,
                    "correctness work limit",
                ),
            )
            for index, sample in enumerate(samples)
        ]
    if raw["correctness_samples"]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "timed train session carries correctness rows")
    positions: list[tuple[JsonValue, JsonObject, int]] = []
    for item in train_session_observations(metadata):
        record = require_object(item, "train session interval")
        require_exact_fields(record, _INTERVAL_FIELDS, "train session interval")
        position = require_object(record["position"], "position")
        counts = require_object(record["counts"], "counts")
        work_limit = require_integer(
            counts["session_work_limit"], 1, TRAIN_SESSION_SAFETY_BOUND, "L"
        )
        positions.append((record["sample"], position, work_limit))
    return positions


def _verify_context(
    context: JsonObject,
    source: JsonObject,
    position: JsonObject,
    counts: JsonObject,
    *,
    prior_scored_run_ns: int,
) -> None:
    expected_fields = (
        _CONTEXT_FIELDS | {"measured_interval_count"}
        if "measured_interval_count" in counts
        else _CONTEXT_FIELDS
    )
    require_exact_fields(context, expected_fields, "train session context")
    if (
        context["kind"] != TRAIN_SESSION_BASIS
        or context["policy"] != TRAIN_SESSION_POLICY
        or context["stage"] != position["stage"]
        or context["ordinal"] != position["ordinal"]
        or context["source"] != source
        or context["prior_scored_run_ns"] != prior_scored_run_ns
        or any(context[field] != counts[field] for field in counts)
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "retained train session context differs")


def _verify_sample_envelope(directory: Path, sample: JsonObject, trace: JsonObject) -> None:
    exchanges = require_array(trace["exchanges"], "exchanges")
    ready = require_object(exchanges[0], "READY")
    if sample["session_empty"] != exchanges[1]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session empty exchange differs")
    if sample["preparation_to_ready"] != ready["preparation_wall_observation"]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session preparation boundary differs")
    response = load_json(directory / "worker-response.json", "worker response", canonical=True)
    verify_session_load_sample(ready, sample, response)


def _record_scored_sample(
    scored: _ReplayedScored,
    entry: JsonObject,
    trace: JsonObject,
    replayed: JsonObject,
) -> None:
    position = require_object(entry["position"], "position")
    sample = require_object(entry["sample"], "sample")
    counts = require_object(entry["counts"], "counts")
    if position["ordinal"] != len(scored.records):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "scored interval ordinal out of order")
    if sample["duration_ns"] != replayed["measured_duration_ns"]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "retained measured duration differs")
    timed = type(replayed["measured_duration_ns"]) is int
    expected_mem = trace_steady_memory(trace, replayed)
    if timed:
        if expected_mem is None or "external_memory" not in sample:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", "timed scored train session is missing steady_step_memory"
            )
        if sample["external_memory"] != expected_mem:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", "retained sample steady memory differs from trace"
            )
        scored.memories.append(expected_mem)
    elif expected_mem is not None or "external_memory" in sample:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "untimed scored interval must not carry steady_step_memory"
        )
    scored.records.append(replayed)
    scored.counts.append(counts)
    scored.scored_run_ns += sum(session_interval_durations_ns(replayed))


def _verify_correctness_sessions(
    root: Path,
    raw: JsonObject,
    metadata: JsonObject,
    source: JsonObject,
    sessions: _VerifiedSessions,
) -> None:
    samples = require_array(raw["correctness_samples"], "correctness_samples")
    if len(samples) != MINIMUM_INDEPENDENT_EXECUTIONS:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "two untimed training sessions required")
    for ordinal, item in enumerate(samples):
        sample = require_object(item, "correctness sample")
        context = require_object(sample["session_context"], "context")
        _verify_context(
            context, source, {"stage": "correctness", "ordinal": ordinal}, {}, prior_scored_run_ns=0
        )
        directory = root / "samples" / str(sample["sample_id"])
        trace = load_json(directory / "session-trace.json", "session trace", canonical=True)
        if trace["context"] != context:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "correctness trace context differs")
        replayed = sessions.record(directory, trace)
        if replayed != sample["session_time_budget"]:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "replayed correctness session differs")
        if sample["duration_ns"] is not None:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "correctness sample must stay untimed")
        if sample["finish_duration_ns"] != replayed["finish_duration_ns"]:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "retained FINISH duration differs")
        _verify_sample_envelope(directory, sample, trace)
    expected_rep = sessions.repeatability([])
    if metadata["repeatability_observation"] != expected_rep:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train correctness repeatability differs")


def _replay_benchmark_observations(
    root: Path, metadata: JsonObject, sessions: _VerifiedSessions, source: JsonObject
) -> _ReplayedScored:
    scored = _ReplayedScored()
    started_ns = metadata.get("started_ns")
    for item in train_session_observations(metadata):
        entry = require_object(item, "interval")
        sample = require_object(entry["sample"], "sample")
        position = require_object(entry["position"], "position")
        counts = require_object(entry["counts"], "counts")
        context = require_object(sample["session_context"], "context")
        prior_scored = scored.scored_run_ns if position["stage"] == "score" else 0
        _verify_context(context, source, position, counts, prior_scored_run_ns=prior_scored)
        if context["point_started_ns"] != started_ns:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "session trace point_started_ns differs")
        directory = root / "samples" / str(sample["sample_id"])
        trace = load_json(directory / "session-trace.json", "session trace", canonical=True)
        if trace["context"] != context:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "retained session trace context differs")
        replayed = sessions.record(directory, trace)
        if replayed != sample["session_time_budget"]:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "replayed train session record differs")
        if sample["finish_duration_ns"] != replayed["finish_duration_ns"]:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "retained FINISH duration differs")
        _verify_sample_envelope(directory, sample, trace)
        if position["stage"] == "score":
            _record_scored_sample(scored, entry, trace, replayed)
    return scored


def verify_train_session_metadata(
    root: Path, raw: JsonObject, *, selected_engine: str | None = None
) -> dict[Path, TrainedWeightsProof]:
    """Recompute every trace, scored-RUN budget chain, frozen counts, growth check, and outcome."""
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TrainTimeBudget.from_parameters(parameters)
    metadata = require_object(raw["train_session"], "train_session")
    limit_reason = metadata.get("limit_reason")
    expected_fields = (
        _METADATA_FIELDS | {"step_safety_stop"}
        if limit_reason == "step_safety_limit"
        else (
            _METADATA_FIELDS | {"later_start_stop"}
            if limit_reason in LATER_START_FAILURE_REASONS
            else (
                _METADATA_FIELDS | {"point_wall_stop"}
                if limit_reason == POINT_WALL_TIME_LIMIT_REASON and "point_wall_stop" in metadata
                else _METADATA_FIELDS
            )
        )
    )
    require_exact_fields(metadata, expected_fields, "train_session metadata")
    if limit_reason == "step_safety_limit":
        verify_step_safety_stop_metadata(root, metadata, budget)
    elif limit_reason in LATER_START_FAILURE_REASONS:
        verify_later_start_stop_metadata(metadata, budget)
    elif "point_wall_stop" in metadata:
        verify_point_wall_stop_metadata(root, metadata, budget)
    expected_inputs = training_input_summary(
        load_json(root / "profile.json", "retained profile", canonical=True)
    )
    if metadata["training_inputs"] != expected_inputs:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session training_inputs differ")
    execution = require_object(raw["requested_execution"], "execution")
    binding = require_object(raw["binding"], "binding")
    source = source_projection(binding)
    sessions = _VerifiedSessions(
        parameters,
        comparison_training_engine(selected_engine, binding),
        authenticated_route_repeatability(root, execution, binding),
    )
    if raw["report_kind"] == "correctness":
        _verify_correctness_sessions(root, raw, metadata, source, sessions)
        return sessions.weights
    if raw["report_kind"] != "benchmark":
        return {}
    scored = _replay_benchmark_observations(root, metadata, sessions, source)
    if len(scored.records) > budget.starts_per_point:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "scored starts exceed declared start schedule")
    _verify_frozen_and_checks(raw, metadata, budget, scored, sessions)
    return sessions.weights


def _verify_frozen_counts(
    metadata: JsonObject, budget: TrainTimeBudget, scored: _ReplayedScored
) -> JsonObject | None:
    cal_obj = metadata["calibration"]
    expected_frozen: JsonObject | None = None
    if cal_obj is not None:
        cal_rec = require_object(
            require_object(require_object(cal_obj, "calibration")["sample"], "sample")[
                "session_time_budget"
            ],
            "calibration record",
        )
        expected_frozen = freeze_calibration(cal_rec, budget.cycle_length)
    if metadata["frozen"] != expected_frozen:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "frozen {W, R_warm, N, L} counts differ")
    if expected_frozen is None:
        if scored.counts:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", "scored intervals present without frozen counts"
            )
        return None
    for ordinal, counts in enumerate(scored.counts):
        expected_counts = scored_start_counts(expected_frozen, budget, ordinal)
        if counts != expected_counts:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY",
                "scored interval counts differ from frozen calibration or schedule",
            )
    return expected_frozen


def _verify_finish_reference_entry(ordinal: int, ref_entry: JsonObject, measured_n: int) -> None:
    if ref_entry["position"] != {"stage": "finish_reference", "ordinal": ordinal}:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "finish_reference position differs")
    ref_sample = require_object(ref_entry["sample"], "finish reference sample")
    ref_rec = require_object(ref_sample["session_time_budget"], "finish reference record")
    ref_work = require_integer(
        ref_rec["completed_total_work"], 1, TRAIN_SESSION_SAFETY_BOUND, "finish reference work"
    )
    if ref_work >= measured_n:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY",
            "finish_reference completed work must be strictly less than N",
        )


def _verify_finish_reference(
    expected_frozen: JsonObject | None,
    ref_obj: JsonValue,
    scored: _ReplayedScored,
) -> JsonObject | None:
    if expected_frozen is None or int(str(expected_frozen["N"])) == 1:
        if ref_obj is not None:
            message = (
                "finish_reference present without frozen counts"
                if expected_frozen is None
                else "finish_reference is forbidden when N == 1"
            )
            raise BenchmarkError("BENCH_SESSION_REPLAY", message)
        return None
    measured_n = int(str(expected_frozen["N"]))
    if ref_obj is None:
        if scored.records:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", "finish_reference is required when N > 1 with scored runs"
            )
        return None
    ref_entry = require_object(ref_obj, "finish_reference")
    _verify_finish_reference_entry(0, ref_entry, measured_n)
    return ref_entry


def _verify_budget_limits(
    metadata: JsonObject,
    budget: TrainTimeBudget,
    scored: _ReplayedScored,
    expected_frozen: JsonObject | None,
) -> None:
    if expected_frozen is None:
        return
    started = require_integer(metadata["started_ns"], 1, (1 << 63) - 1, "point start")
    completed = require_integer(
        metadata["completed_ns"], started, (1 << 63) - 1, "point completion"
    )
    verify_point_time_limits(
        budget,
        metadata["limit_reason"],
        scored.records,
        elapsed_ns=completed - started,
        allowed_limits=_SCORED_POINT_LIMITS,
    )


def _verify_frozen_and_checks(
    raw: JsonObject,
    metadata: JsonObject,
    budget: TrainTimeBudget,
    scored: _ReplayedScored,
    sessions: _VerifiedSessions,
) -> None:
    expected_frozen = _verify_frozen_counts(metadata, budget, scored)
    _verify_budget_limits(metadata, budget, scored, expected_frozen)
    ref_entry = _verify_finish_reference(expected_frozen, metadata["finish_reference"], scored)
    expected_growth = check_finish_growth(
        expected_frozen,
        ref_entry,
        scored.records,
    )
    if metadata["finish_growth_check"] != expected_growth:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "FINISH growth assessment differs")
    rep_obs = require_object(metadata["repeatability_observation"], "repeatability_observation")
    expected_rep = sessions.repeatability(scored.records)
    if rep_obs != expected_rep:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session repeatability differs")
    expected_outcome = train_point_outcome(
        metadata, expected_growth, expected_rep, budget.interval_count
    )
    if metadata["outcome"] != expected_outcome:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session outcome differs")
    if "external_memory" not in raw:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session raw lacks external_memory")
    gpu_route = is_gpu_execution(require_object(raw["requested_execution"], "execution"))
    expected_memory = aggregate_session_memory(scored.memories, is_gpu_route=gpu_route)
    if raw["external_memory"] != expected_memory:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "aggregated steady memory differs")
