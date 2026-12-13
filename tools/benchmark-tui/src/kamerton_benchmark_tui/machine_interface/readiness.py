"""Readiness observations: `readiness --json` and the watch stream's readiness_observed."""

from __future__ import annotations

from dataclasses import dataclass

from .fields import Fields

READINESS_SCHEMA = "kamerton.benchmark-readiness/v1"
SEVERITIES = frozenset({"information", "warning"})


@dataclass(frozen=True)
class ReadinessWarning:
    category: str
    severity: str
    observed: str
    threshold: str
    source: str
    effect: str


@dataclass(frozen=True)
class ReadinessReport:
    """Development warnings only: the harness itself states `benchmark_fitness_claim: none`."""

    warnings: tuple[ReadinessWarning, ...]
    mains_status: str
    load_average_milli: int | None
    maximum_millicelsius: int | None
    available_memory_bytes: int | None
    memory_status: str
    competing_clients: tuple[str, ...]
    logical_cpu_count: int


def read_readiness(data: Fields) -> ReadinessReport:
    data.constant("schema", READINESS_SCHEMA)
    data.constant("benchmark_fitness_claim", "none")
    observations = data.child("observations")
    memory = observations.child("memory")
    return ReadinessReport(
        warnings=tuple(
            ReadinessWarning(
                category=warning.text("category"),
                severity=warning.choice("severity", SEVERITIES),
                observed=warning.text("observed"),
                threshold=warning.text("threshold"),
                source=warning.text("source"),
                effect=warning.text("effect"),
            )
            for warning in data.children("warnings")
        ),
        mains_status=observations.child("mains").text("status"),
        load_average_milli=observations.child("load").optional_integer("load_average_1m_milli"),
        maximum_millicelsius=observations.child("temperature").optional_integer(
            "maximum_millicelsius"
        ),
        available_memory_bytes=memory.optional_integer("mem_available_bytes"),
        memory_status=memory.text("status"),
        competing_clients=observations.texts("competing_client_names"),
        logical_cpu_count=data.integer("logical_cpu_count"),
    )
