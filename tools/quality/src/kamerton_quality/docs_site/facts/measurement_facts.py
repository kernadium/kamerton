"""Measurement session count and machine-limits facts read fail-closed from live rules."""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.hardware_limits.task_limits import (
    COMPUTE_POINT_ARITHMETIC_INTENSITY_FLOOR,
    TaskWork,
    operand_format,
    point_is_compute,
)
from kamerton_benchmark.publication.public_rows.work import registered_batch_work

from .engine_catalog import EngineCatalog
from .spec_views import load_json_object, require_int, require_object

_MEASUREMENT_SPEC_PATH = "spec/decisions/MEAS-001.json"
_MACHINE_LIMITS_RULE_SOURCES = (
    "tools/test-harness/src/kamerton_benchmark/hardware_limits/task_limits.py",
    "tools/test-harness/src/kamerton_benchmark/publication/public_rows/work.py",
    "tools/test-harness/src/kamerton_benchmark/preview/preview_limits.py",
)


def measurement_input_paths(root: Path) -> tuple[Path, ...]:
    """Return the measurement decision file consumed by measurement_facts."""
    return (root / _MEASUREMENT_SPEC_PATH,)


def machine_limits_input_paths(root: Path) -> tuple[Path, ...]:
    """Return the profiles and rule sources consumed by machine_limits_facts."""
    return (
        *sorted((root / "benchmarks/profiles").glob("network-*.json")),
        *sorted((root / "benchmarks/profiles").glob("training-*.json")),
        *(root / relative for relative in _MACHINE_LIMITS_RULE_SOURCES),
    )


def _session_sampling_counts(
    normative: dict[str, object], section_key: str, label: str
) -> tuple[int, int, int]:
    session = require_object(normative, section_key, f"{_MEASUREMENT_SPEC_PATH} normative_value")
    selected_sampling = require_object(
        session, "selected_sampling", f"{_MEASUREMENT_SPEC_PATH} {label}"
    )
    selected_precision = require_object(
        session, "selected_precision", f"{_MEASUREMENT_SPEC_PATH} {label}"
    )
    interval_count = require_int(
        selected_sampling, "interval_count", f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling"
    )
    starts_per_point = require_int(
        selected_sampling,
        "starts_per_point",
        f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling",
    )
    estimate_count = require_int(
        selected_precision, "estimate_count", f"{_MEASUREMENT_SPEC_PATH} {label} selected_precision"
    )
    if interval_count < 1:
        raise ValueError(
            f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling.interval_count must be positive"
        )
    if starts_per_point < 1:
        raise ValueError(
            f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling.starts_per_point must be positive"
        )
    if interval_count != estimate_count:
        raise ValueError(
            f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling.interval_count ({interval_count}) "
            f"does not match selected_precision.estimate_count ({estimate_count})"
        )
    schedule = selected_sampling.get("interval_schedule")
    if (
        not isinstance(schedule, list)
        or len(schedule) != starts_per_point
        or not all(
            isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in schedule
        )
        or sum(schedule) != interval_count
        or len(set(schedule)) != 1
    ):
        raise ValueError(
            f"{_MEASUREMENT_SPEC_PATH} {label} selected_sampling.interval_schedule "
            f"must contain {starts_per_point} equal positive entries summing to {interval_count}"
        )
    return interval_count, starts_per_point, schedule[0]


def measurement_facts(root: Path) -> dict[str, int]:
    """Derive MEAS-001 scored start and interval counts fail-closed from forward and training."""
    document = load_json_object(root / _MEASUREMENT_SPEC_PATH)
    normative = require_object(document, "normative_value", _MEASUREMENT_SPEC_PATH)
    forward_counts = _session_sampling_counts(
        normative, "ordinary_forward_session_completed_work", "forward session"
    )
    train_counts = _session_sampling_counts(
        normative, "ordinary_train_session_completed_work", "training session"
    )
    if forward_counts != train_counts:
        raise ValueError(
            f"{_MEASUREMENT_SPEC_PATH} forward ({forward_counts[0]}) and training "
            f"({train_counts[0]}) selected_sampling counts differ"
        )
    return {
        "interval_count": forward_counts[0],
        "starts_per_point": forward_counts[1],
        "intervals_per_start": forward_counts[2],
    }


def _join_batches(values: set[int]) -> str:
    ordered = [str(item) for item in sorted(values)]
    if not ordered:
        raise ValueError("registered profiles select zero compute points")
    if len(ordered) == 1:
        return ordered[0]
    return ", ".join(ordered[:-1]) + " and " + ordered[-1]


def machine_limits_facts(root: Path, catalog: EngineCatalog) -> dict[str, object]:
    """Derive compute-point threshold and selected registered batch sets from live rules."""
    formats = {plan.compute_dtype for engine in catalog.engines for plan in engine.benchmark_plans}
    if len(formats) != 1:
        raise ValueError("one compute-point batch list requires one common route operand format")
    operand = operand_format({"compute_dtype": formats.pop()})
    forward_batches: set[int] = set()
    training_batches: set[int] = set()
    for batch_size, work in registered_batch_work(root, operand):
        if point_is_compute(work):
            batches = forward_batches if isinstance(work, TaskWork) else training_batches
            batches.add(batch_size)
    return {
        "compute_point_intensity_floor": COMPUTE_POINT_ARITHMETIC_INTENSITY_FLOOR,
        "compute_forward_batches": _join_batches(forward_batches),
        "compute_training_batches": _join_batches(training_batches),
    }
