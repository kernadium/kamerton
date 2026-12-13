"""Declared non-collection phase timeouts."""

from __future__ import annotations

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_integer,
    require_object,
)

MAXIMUM_PHASE_TIMEOUT_SECONDS = 1800
_TIMEOUT_FIELDS = frozenset(
    {"build_timeout_seconds", "preparation_timeout_seconds", "memory_run_timeout_seconds"}
)


def validate_phase_timeouts(value: JsonValue) -> JsonObject:
    """Validate an explicit build, preparation and memory-run timeout object."""
    timeouts = require_object(value, "explicit non-collection timeouts")
    require_exact_fields(timeouts, _TIMEOUT_FIELDS, "explicit non-collection timeouts")
    for field in sorted(_TIMEOUT_FIELDS):
        require_integer(timeouts[field], 1, MAXIMUM_PHASE_TIMEOUT_SECONDS, field)
    return timeouts


def explicit_timeout_seconds(parameters: JsonObject | None, field: str) -> int:
    """Read a required explicit non-collection phase timeout."""
    if field not in _TIMEOUT_FIELDS:
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", f"unknown timeout field {field}")
    if parameters is None or "timeouts" not in parameters:
        raise BenchmarkError("BENCH_MEAS_PARAMETERS", f"missing explicit timeouts for {field}")
    timeouts = validate_phase_timeouts(parameters["timeouts"])
    return require_integer(timeouts[field], 1, MAXIMUM_PHASE_TIMEOUT_SECONDS, field)
