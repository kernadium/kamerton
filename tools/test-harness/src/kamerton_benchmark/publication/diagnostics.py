"""Descriptive costs from existing runs; no new clock boundary or speed claim."""

from __future__ import annotations

from decimal import Decimal

from ..forward_session.parameters import SESSION_BASIS, is_session
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_integer,
    require_object,
)
from ..statistics import decimal_text
from ..train_session.parameters import TRAIN_SESSION_BASIS, is_train_session

_MAXIMUM_NS = (1 << 63) - 1


def not_applicable_to_session(reason: str, *, measurement_basis: str = SESSION_BASIS) -> JsonObject:
    """Name the session method whose own evidence does not carry fixed-cost pairs."""
    return {
        "status": "not_applicable",
        "reason": reason,
        "measurement_basis": measurement_basis,
    }


def fixed_cost(raw: JsonObject) -> JsonObject:
    """Disclose fixed-cost applicability for session results.

    A session result times one RUN per fresh session, so it has no step-count pairs;
    its report discloses preparation_to_ready and load_to_ready as observed instead.
    """
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if is_session(parameters) or is_train_session(parameters):
        basis = TRAIN_SESSION_BASIS if is_train_session(parameters) else SESSION_BASIS
        return not_applicable_to_session(
            "no_short_and_long_step_count_pairs_preparation_to_ready_is_in_the_report",
            measurement_basis=basis,
        )
    raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")


def wall_time_breakdown(
    total_ns: int, timed_ns: int, design: JsonObject, phases: JsonObject
) -> JsonObject:
    """Account for every nanosecond without counting design runs as harness overhead.

    Callers must supply observed nonoverlapping intervals. Missing chronology is not zero.
    """
    total = require_integer(total_ns, 1, _MAXIMUM_NS, "total wall time")
    timed = require_integer(timed_ns, 0, total, "scored invocation time")
    if set(design) != {"calibration", "pilot", "memory", "warmup"} or set(phases) != {
        "initialization",
        "fitness",
        "ready",
        "finish",
        "unattributed",
    }:
        raise BenchmarkError("BENCH_OVERHEAD_PHASES", "complete named cost categories are required")
    design_ns = sum(require_integer(value, 0, total, name) for name, value in design.items())
    overhead = sum(require_integer(value, 0, total, name) for name, value in phases.items())
    if total != timed + design_ns + overhead or total == design_ns:
        raise BenchmarkError("BENCH_OVERHEAD_ACCOUNTING", "wall-time partitions do not sum exactly")
    fraction = Decimal(overhead) / Decimal(total - design_ns)
    return {
        "status": "observed",
        "total_ns": total,
        "scored_work_ns": timed,
        "design_unscored_ns": dict(design),
        "overhead_phases_ns": dict(phases),
        "overhead_ns": overhead,
        "overhead_fraction_outside_design": decimal_text(fraction),
        "target": "0.10",
        "target_status": "met" if fraction <= Decimal("0.10") else "analysis_required",
        "target_is_eligibility_gate": False,
    }
