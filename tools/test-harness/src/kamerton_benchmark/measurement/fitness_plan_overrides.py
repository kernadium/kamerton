"""How changed machine fitness checks reach a prepared plan and a session start."""

from __future__ import annotations

from typing import cast

from ..jsonio import BenchmarkError, JsonObject, require_object, require_string
from .measurement_parameters import (
    FITNESS_OVERRIDES_FIELD,
    effective_fitness,
    parse_fitness_overrides,
)


def parse_fitness_override_mapping(mapping: JsonObject) -> dict[str, str]:
    """Normalize and validate an already-structured mapping of fitness overrides."""
    return parse_fitness_overrides(
        [f"{name}={require_string(value, 'fitness override')}" for name, value in mapping.items()]
    )


def fitness_thresholds(parameters: JsonObject | None) -> JsonObject:
    """The enforced fitness thresholds of recorded measurement parameters; none without them."""
    if parameters is None:
        return {}
    return effective_fitness(require_object(parameters["fitness"], "fitness"))


def record_requested_overrides(
    identity: JsonObject,
    requested: tuple[str, ...],
    *,
    observation: JsonObject | None = None,
) -> None:
    """Keep the changed checks a plan was prepared with in its machine identity."""
    plan_overrides = parse_fitness_overrides(list(requested)) if requested else {}
    observed_overrides = (
        parse_fitness_override_mapping(
            require_object(observation[FITNESS_OVERRIDES_FIELD], "observed fitness overrides")
        )
        if observation is not None and FITNESS_OVERRIDES_FIELD in observation
        else {}
    )
    for name, value in observed_overrides.items():
        if name in plan_overrides and plan_overrides[name] != value:
            raise BenchmarkError(
                "BENCH_ARGUMENTS",
                f"fitness check {name}={plan_overrides[name]} conflicts with observed "
                f"runtime override {name}={value}",
            )
    combined = {**observed_overrides, **plan_overrides}
    if combined:
        require_object(identity["machine"], "machine")[FITNESS_OVERRIDES_FIELD] = cast(
            JsonObject, combined
        )


def attach_fitness_overrides(fitness: JsonObject, machine: JsonObject) -> None:
    """Record each changed check beside the default it replaces; refuse a check the plan lacks."""
    if FITNESS_OVERRIDES_FIELD not in machine:
        return
    requested = require_object(machine[FITNESS_OVERRIDES_FIELD], "fitness overrides")
    if not set(requested) <= set(fitness):
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "this plan has no such fitness check: "
            + ", ".join(sorted(set(requested) - set(fitness))),
        )
    fitness[FITNESS_OVERRIDES_FIELD] = {
        name: {"default": fitness[name], "value": value} for name, value in requested.items()
    }
