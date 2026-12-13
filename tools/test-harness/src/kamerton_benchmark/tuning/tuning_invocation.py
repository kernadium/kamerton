"""One fixed-work ordinary invocation in the existing supervised measurement pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..machine.measurement_fitness import assess_environment, assess_fitness, mains_checked
from ..machine.measurement_memory import apply_memory_projection
from ..measurement.measurement_memory_run import collect_memory_run
from ..measurement.measurement_parameters import maximum_measurement_count
from ..measurement.measurement_samples import sample_scope
from ..measurement.session_measurement import session_configuration
from ..publication.wall_observation import session_load_report
from ..results.report import IDENTITY_FIELDS
from ..runtime.route_inputs import route_report_identity
from .tuning_parameters import context_total_work, context_work_count, tuning_context

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

TUNING_POSITION: JsonObject = {"arm": "B", "pair_index": None, "ordinal": 0}
_TUNING_RAW_FIELDS = frozenset({"context", "sample", "before", "after", "one_step_identity"})


def collect_tuning_invocation(
    context: MeasurementContext,
    sample_executor: Callable[[MeasurementContext, JsonObject, JsonObject, int], JsonObject],
    boundary_observer: Callable[[JsonObject, JsonObject, JsonObject], JsonObject],
) -> JsonObject:
    """Reuse ordinary sample/completion/custody for a single tuning invocation."""
    invocation = require_object(tuning_context(context.adaptive_context), "tuning context")
    if context.lock is None:
        raise BenchmarkError("BENCH_TUNING_LOCK", "fixed work requires the continuous shared lock")
    count = context_total_work(invocation)
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    require_integer(count, 1, maximum_measurement_count(parameters), "fixed work")
    live = replace(
        context,
        deadline_ns=require_integer(
            invocation["deadline_ns"], 1, (1 << 63) - 1, "comparison deadline"
        ),
    )
    observe = partial(
        boundary_observer, context.cell.requested_execution, context.binding, context.lock
    )
    before = observe()
    # Raw empty roundtrip is retained; never subtracted from ordinary invocation time.
    handshake = context.worker.ping()
    metadata: JsonObject = {
        "context": invocation,
        "sample": None,
        "before": before,
        "after": None,
        "one_step_identity": None,
    }
    observations: JsonObject = {
        "warmup": [],
        "pairs": [],
        "correctness_samples": [],
        "ipc_diagnostics": [handshake],
        "warmup_stability_observed": False,
        "session_start": context.session_start,
        "tuning": metadata,
    }
    if invocation["stage"] == "arm_memory":
        # A separate ordinary untimed collector, never an extra scored session or RUN.
        collect_memory_run(live, observations)
    else:
        metadata["sample"] = sample_executor(live, sample_scope(live), TUNING_POSITION, count)
    metadata["after"] = observe()
    return observations


def tuning_positions(raw: JsonObject) -> list[tuple[JsonValue, JsonObject, int]]:
    """The common replay verifies the one sample's requests/artifacts/state/exit."""
    metadata = require_object(raw["tuning"], "tuning observations")
    require_exact_fields(metadata, _TUNING_RAW_FIELDS, "tuning observations")
    context = require_object(
        tuning_context(require_object(metadata["context"], "context")), "context"
    )
    config = session_configuration(context)
    if ("memory_run" in raw) != (context["supplemental_run"] != "deferred"):
        raise BenchmarkError("BENCH_TUNING_MEMORY", "supplemental run differs from declaration")
    eligible_check = config["one_step_check"] is True and context["ordinal"] in (0, 1)
    if metadata["one_step_identity"] is not None and (
        not eligible_check or "memory_run" not in raw
    ):
        raise BenchmarkError(
            "BENCH_TUNING_ONE_STEP", "one-step claim lacks the existing eligible untimed attempt"
        )
    if eligible_check and "memory_run" in raw and metadata["one_step_identity"] is None:
        raise BenchmarkError(
            "BENCH_TUNING_ONE_STEP", "one-step attempt omitted its observed/unavailable identity"
        )
    if (
        raw["report_kind"] != "benchmark"
        or raw["warmup"]
        or raw["pairs"]
        or raw["correctness_samples"]
    ):
        raise BenchmarkError(
            "BENCH_TUNING_SAMPLE", "tuning contains unexpected non-tuning measurement work"
        )
    if len(require_array(raw["ipc_diagnostics"], "empty roundtrip")) != 1:
        raise BenchmarkError("BENCH_TUNING_SAMPLE", "one raw empty roundtrip is required")
    if context["stage"] == "arm_memory":
        if metadata["sample"] is not None:
            raise BenchmarkError("BENCH_TUNING_MEMORY", "untimed arm collector contains a score")
        return []
    return [(metadata["sample"], TUNING_POSITION, context_total_work(context))]


def _invocation_fitness(raw: JsonObject, sample: JsonObject | None) -> list[JsonValue]:
    thresholds = require_object(
        require_object(raw["measurement_parameters"], "parameters")["fitness"], "fitness"
    )
    metadata = require_object(raw["tuning"], "tuning observations")
    initial = require_object(raw["session_start"], "pre-preparation fitness")
    start_fitness = assess_fitness(initial, initial, thresholds)
    runtime_fitness = assess_fitness(
        require_object(metadata["before"], "before"),
        require_object(metadata["after"], "after"),
        thresholds,
        check_start=False,
    )
    complaints: list[JsonValue] = [
        *require_array(start_fitness["complaint_codes"], "start complaints"),
        *require_array(runtime_fitness["complaint_codes"], "runtime complaints"),
    ]
    if sample is not None:
        complaints.extend(
            assess_environment(
                require_object(sample["environment_diagnostics"], "environment")
                if sample["environment_diagnostics"] is not None
                else None,
                thresholds["power_profile"],
                mains_checked=mains_checked(thresholds),
            )
        )
    return cast(list[JsonValue], sorted({str(value) for value in complaints}))


def _reported_work(raw: JsonObject, invocation: JsonObject) -> JsonValue:
    if invocation["stage"] == "arm_memory":
        memory = require_object(raw["memory_run"], "arm memory")
        return memory["step_count"] if memory["status"] == "succeeded" else None
    if invocation["stage"] == "warm_calibration":
        return context_total_work(invocation)
    return context_work_count(invocation)


def derive_tuning_invocation_report(raw: JsonObject, schema: str) -> JsonObject:
    """Missing correctness evidence permits internal timing, never official qualification."""
    positions = tuning_positions(raw)
    parameters = require_object(raw["measurement_parameters"], "parameters")
    metadata = require_object(raw["tuning"], "tuning observations")
    invocation = require_object(metadata["context"], "context")
    config = session_configuration(invocation)
    memory_only = invocation["stage"] == "arm_memory"
    sample_value = (
        require_object(raw["memory_run"], "arm memory")["sample"]
        if memory_only
        else positions[0][0]
    )
    sample = require_object(sample_value, "ordinary sample") if sample_value is not None else None
    duration = None
    handshake = raw["ipc_diagnostics"]
    if not memory_only:
        timed = require_object(sample, "timed sample")
        duration = require_integer(timed["duration_ns"], 1, (1 << 63) - 1, "ordinary duration")
        if config["transport"] == "ordinary_session":
            handshake = [timed["session_empty"]]
    report: JsonObject = {
        **{field: raw[field] for field in IDENTITY_FIELDS},
        "schema": schema,
        "report_kind": "benchmark",
        "requested_execution": raw["requested_execution"],
        "route_identity": route_report_identity(require_object(raw["binding"], "binding")),
        "measurement_parameters": parameters,
        "timing_scope": raw["timing_scope"],
        "measurement_claim": "none",
        "publication_eligible": False,
        "qualification": "unqualified",
        "qualification_artifact_binding": "bytes_only_not_semantic_acceptance",
        "tuning": {
            "mode": "tuning_v1",
            "scope": "untimed_arm_memory" if memory_only else config["transport"],
            "duration_ns": duration,
            "completed_work": _reported_work(raw, invocation),
            "fitness_complaints": _invocation_fitness(raw, sample),
            "correctness": {
                "status": "not_verified",
                "reason": "matching_build_settings_and_saved_choices_evidence_not_bound",
            },
            "context": metadata["context"],
            "empty_handshake": handshake,
            "empty_handshake_subtracted": False,
            "steady_state_claim": False,
            "one_step_identity": metadata["one_step_identity"],
            "supplemental_run": {
                "purpose": invocation["supplemental_run"],
                "status": require_object(raw["memory_run"], "supplemental run")["status"]
                if "memory_run" in raw
                else "not_measured",
                "per_invocation_observations": (
                    "authenticated_external_observations_in_sample_records"
                ),
            },
        },
    }
    if not memory_only and config["transport"] == "ordinary_session":
        report.update(
            session_load_report(
                [
                    {
                        **require_object(sample_value, "ordinary session sample"),
                        "stage": invocation["stage"],
                    }
                ]
            )
        )
    apply_memory_projection(report, raw)
    return report
