"""Explicit measurement inputs bound to the authenticated selected MEAS procedure."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median

from ..adaptive.adaptive_parameters import MAXIMUM_ORDINARY_TRAIN_STEPS, validate_stated_change
from ..forward_session.parameters import is_session
from ..forward_session.time_budget import validate_time_budget
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..statistics import decimal_text
from ..time_budget.measurement_selection import (
    authenticated_meas,
    energy_required_for_speed,
    forward_session_parameters,
    parse_cell_phase,
    train_session_parameters,
    validate_selected_measurement_parameters,
)
from ..train_session.parameters import (
    TRAIN_SESSION_SAFETY_BOUND,
    is_train_session,
    validate_train_session_parameters,
)
from .measurement_inference_inputs import MAXIMUM_CYCLE_INPUTS, MAXIMUM_FORWARD_COUNT
from .measurement_timeouts import validate_phase_timeouts

__all__ = [
    "CHANGEABLE_FITNESS_CHECKS",
    "FITNESS_OFF",
    "FITNESS_OVERRIDES_FIELD",
    "INFERENCE_REFUSAL_REASON",
    "INFERENCE_UNSUPPORTED_REASON",
    "MAX_TRAIN_STEPS",
    "PARAMETER_FIELDS",
    "STATE_RECORDS_MODE",
    "authenticated_meas",
    "changed_check_statements",
    "decimal_parameter",
    "disabled_fitness_checks",
    "effective_fitness",
    "energy_required_for_speed",
    "fitness_overrides",
    "forward_session_parameters",
    "maximum_measurement_count",
    "parse_cell_phase",
    "parse_fitness_overrides",
    "precision_observation",
    "records_only",
    "train_session_parameters",
    "validate_measurement_parameters",
    "validate_selected_measurement_parameters",
]

PARAMETER_FIELDS = frozenset({"sampling", "fitness", "lock_identity", "precision"})
STATE_RECORDS_MODE = "records_only_diagnostic_v1"
INFERENCE_REFUSAL_REASON = "inference_measurement_not_selected"
INFERENCE_UNSUPPORTED_REASON = (
    "inference_speed_and_energy_not_measured_resident_path_not_implemented"
)


def records_only(parameters: JsonObject) -> bool:
    return parameters.get("state_retention") == STATE_RECORDS_MODE


MAX_TRAIN_STEPS = MAXIMUM_ORDINARY_TRAIN_STEPS


def maximum_measurement_count(parameters: JsonObject) -> int:
    """Training uses the protocol safety bound; forward uses the single-request forward limit."""
    if is_train_session(parameters):
        return TRAIN_SESSION_SAFETY_BOUND
    return MAXIMUM_FORWARD_COUNT if is_session(parameters) else MAX_TRAIN_STEPS


_LOAD_AVERAGE_FITNESS_FIELDS = frozenset(
    {
        "gpu_busy_percent_max",
        "load_average_1m_max",
        "competing_accelerator_processes_max",
        "mains_required",
        "power_profile",
    }
)
_CPU_FITNESS_FIELDS = (_LOAD_AVERAGE_FITNESS_FIELDS - {"load_average_1m_max"}) | {
    "cpu_busy_percent_max",
    "cpu_observation_seconds",
}


# A developer may change a machine fitness check named by its plan threshold: switch it off or set
# another limit. Any change makes the result not publishable and not a reference. Correctness,
# source and binary identity and the shared machine lock are not thresholds and cannot be named.
CHANGEABLE_FITNESS_CHECKS = (
    "competing_accelerator_processes_max",
    "cpu_busy_percent_max",
    "gpu_busy_percent_max",
    "load_average_1m_max",
    "mains_required",
)
FITNESS_OVERRIDES_FIELD = "fitness_overrides"
FITNESS_OFF = "off"
_OVERRIDE_FIELDS = frozenset({"default", "value"})


def _override_value(name: str, value: JsonValue) -> None:
    if value == FITNESS_OFF:
        return
    if name == "mains_required":
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", "mains_required can only be set to off")
    decimal_parameter(value, name)


def parse_fitness_overrides(items: list[str]) -> dict[str, str]:
    """Parse repeated NAME=VALUE options (VALUE a number or off); refuse anything else."""
    result: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or name not in CHANGEABLE_FITNESS_CHECKS or name in result:
            raise BenchmarkError(
                "BENCH_ARGUMENTS",
                f"fitness check must be one of {', '.join(CHANGEABLE_FITNESS_CHECKS)} given once "
                "as NAME=VALUE or NAME=off; correctness, identity and the machine lock "
                f"cannot be changed: {item!r}",
            )
        _override_value(name, value)
        result[name] = value
    return result


def fitness_overrides(fitness: JsonObject) -> JsonObject:
    return require_object(fitness.get(FITNESS_OVERRIDES_FIELD, {}), "fitness overrides")


def changed_check_statements(fitness: JsonObject) -> list[str]:
    """One statement per changed fitness check, with its default and its new value."""
    return [
        f"{name} (default {_plain(require_object(record, 'override')['default'])},"
        f" new {_plain(require_object(record, 'override')['value'])})"
        for name, record in sorted(fitness_overrides(fitness).items())
    ]


def _plain(value: JsonValue) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def effective_fitness(fitness: JsonObject) -> JsonObject:
    """The thresholds a run enforces: the recorded defaults with every override applied."""
    result = dict(fitness)
    for name, record in fitness_overrides(fitness).items():
        value = require_object(record, "override")["value"]
        if name == "mains_required":
            result[name] = False
        elif value == FITNESS_OFF:
            if name in {"cpu_busy_percent_max", "gpu_busy_percent_max"}:
                result[name] = "100"
        else:
            result[name] = value
    return result


def disabled_fitness_checks(fitness: JsonObject) -> list[str]:
    return sorted(
        name
        for name, record in fitness_overrides(fitness).items()
        if require_object(record, "override")["value"] == FITNESS_OFF
    )


def decimal_parameter(value: JsonValue, label: str, *, minimum: Decimal = Decimal(0)) -> Decimal:
    """Parse an explicit finite decimal, never substitute a recommended threshold."""
    text = require_string(value, label)
    try:
        result = Decimal(text)
    except InvalidOperation as error:
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", f"invalid {label}") from error
    if not result.is_finite() or result < minimum:
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", f"invalid {label}")
    return result


def _validate_fitness(value: JsonValue) -> None:
    fitness = require_object(value, "explicit machine fitness")
    fields = (
        _CPU_FITNESS_FIELDS if "cpu_busy_percent_max" in fitness else _LOAD_AVERAGE_FITNESS_FIELDS
    )
    overrides = fitness.get(FITNESS_OVERRIDES_FIELD)
    require_exact_fields(
        fitness,
        fields | ({FITNESS_OVERRIDES_FIELD} if overrides is not None else set()),
        "explicit machine fitness",
    )
    if overrides is not None:
        recorded = require_object(overrides, "fitness overrides")
        if not recorded or not set(recorded) <= set(CHANGEABLE_FITNESS_CHECKS) & set(fields):
            raise BenchmarkError("BENCH_MEAS_PARAMETERS", "unknown or empty fitness overrides")
        for name, record in recorded.items():
            row = require_object(record, "override")
            require_exact_fields(row, _OVERRIDE_FIELDS, "fitness override")
            _override_value(name, row["value"])
            if row["default"] != fitness[name]:
                raise BenchmarkError("BENCH_MEAS_PARAMETERS", f"override default of {name} differs")
    if fields == _CPU_FITNESS_FIELDS:
        require_integer(fitness["cpu_observation_seconds"], 10, 10, "CPU window seconds")
    for name in sorted(fields - {"mains_required", "power_profile", "cpu_observation_seconds"}):
        decimal_parameter(fitness[name], name)
    require_string(fitness["power_profile"], "explicit recorded power profile")
    if not isinstance(fitness["mains_required"], bool):
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", "mains_required must be explicit Boolean")


def validate_measurement_parameters(value: JsonValue) -> JsonObject:
    parameters = require_object(value, "explicit measurement parameters")
    if is_train_session(parameters):
        return _validate_train_session_envelope(parameters)
    if not is_session(parameters):
        raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")
    require_exact_fields(
        parameters,
        PARAMETER_FIELDS
        | {"measurement_basis", "inference_cycle_length", "session_time_budget"}
        | ({"state_retention"} if "state_retention" in parameters else set())
        | ({"timeouts"} if "timeouts" in parameters else set()),
        "all unselected forward session MEAS settings",
    )
    if "state_retention" in parameters and not records_only(parameters):
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", "unknown state-retention mode")
    if "timeouts" in parameters:
        validate_phase_timeouts(parameters["timeouts"])
    _validate_fitness(parameters["fitness"])
    lock = require_string(parameters["lock_identity"], "explicit shared lock identity")
    if not Path(lock).is_absolute() or ".." in Path(lock).parts:
        raise BenchmarkError(
            "BENCH_MEAS_PARAMETERS", "lock_identity must name an absolute shared lock"
        )
    _validate_session_parameters(parameters)
    return parameters


def _validate_train_session_envelope(parameters: JsonObject) -> JsonObject:
    require_exact_fields(
        parameters,
        PARAMETER_FIELDS
        | {"measurement_basis", "train_cycle_length", "session_time_budget"}
        | ({"state_retention"} if "state_retention" in parameters else set())
        | ({"timeouts"} if "timeouts" in parameters else set()),
        "all unselected train session MEAS settings",
    )
    if "timeouts" in parameters:
        validate_phase_timeouts(parameters["timeouts"])
    _validate_fitness(parameters["fitness"])
    lock = require_string(parameters["lock_identity"], "explicit shared lock identity")
    if not Path(lock).is_absolute() or ".." in Path(lock).parts:
        raise BenchmarkError(
            "BENCH_MEAS_PARAMETERS", "lock_identity must name an absolute shared lock"
        )
    validate_train_session_parameters(parameters)
    change = require_object(parameters["session_time_budget"], "train session time budget")[
        "change"
    ]
    if change is not None:
        validate_stated_change(require_object(change, "stated change"))
    return parameters


def _validate_session_parameters(parameters: JsonObject) -> None:
    validate_time_budget(parameters)
    change = require_object(parameters["session_time_budget"], "session time budget")["change"]
    if change is not None:
        validate_stated_change(require_object(change, "stated change"))
    require_integer(
        parameters["inference_cycle_length"], 1, MAXIMUM_CYCLE_INPUTS, "cyclic input count"
    )
    precision = require_object(parameters["precision"], "precision")
    require_exact_fields(
        precision,
        frozenset({"metric", "maximum_ratio", "positive_estimates_required"}),
        "precision",
    )
    if precision.get("positive_estimates_required") is not True or precision != {
        "metric": "observed_range_over_median",
        "maximum_ratio": "0.10",
        "positive_estimates_required": True,
    }:
        raise BenchmarkError("BENCH_SESSION_PRECISION", "selected interval precision differs")


def precision_observation(estimates: list[Decimal], rule: JsonObject) -> JsonObject:
    """Retain signed estimates and empirical spread; do not invent confidence claims."""
    ordered = sorted(estimates)
    if not ordered or any(not value.is_finite() for value in ordered):
        raise BenchmarkError("BENCH_MEAS_PRECISION", "missing finite timing observations")
    center = median(ordered)
    # empirical precision = (max(step) - min(step)) / abs(median(step)); not a CI.
    spread = ordered[-1] - ordered[0]
    ratio = spread / abs(center) if center != 0 else None
    positive = all(value > 0 for value in ordered)
    within = ratio is not None and ratio <= decimal_parameter(rule["maximum_ratio"], "precision")
    accepted = within and (positive or not rule["positive_estimates_required"])
    return {
        "satisfies_precision_rule": bool(accepted),
        "empirical_spread_only": True,
        "confidence_interval_claim": "none",
        "median": decimal_text(center),
        "minimum": decimal_text(ordered[0]),
        "maximum": decimal_text(ordered[-1]),
        "range": decimal_text(spread),
        "range_over_median": decimal_text(ratio) if ratio is not None else None,
        "all_estimates_positive": positive,
        "rule": rule,
    }
