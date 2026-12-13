"""Readiness banner and observation lines.

Readiness warnings are development warnings (`effect: development_warning_only`). Whether a
condition disqualifies a measurement is MEAS-001 fitness, decided by the harness, never here.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..machine_interface.readiness import ReadinessReport, ReadinessWarning

DEVELOPMENT_ONLY = "development warnings only, not a fitness verdict"
CATEGORY_NAMES = {
    "competing_clients": "competing clients",
    "external_load": "external load",
    "mains_power": "mains power",
    "memory_capacity": "memory",
    "temperature": "temperature",
}
# contract: the harness reports load average and temperature in thousandths
# (load_average_1m_milli, maximum_millicelsius); a unit change would be a new readiness schema.
THOUSAND = Decimal(1000)
BYTES_PER_GIBIBYTE = Decimal(1 << 30)


@dataclass(frozen=True)
class ReadinessBanner:
    level: str
    text: str


def readiness_banner(report: ReadinessReport | None) -> ReadinessBanner:
    if report is None:
        return ReadinessBanner("unknown", "Readiness not observed yet")
    warnings = [warning for warning in report.warnings if warning.severity == "warning"]
    if not warnings:
        return ReadinessBanner("clear", f"Ready: no readiness warnings · {DEVELOPMENT_ONLY}")
    noun = "warning" if len(warnings) == 1 else "warnings"
    phrases = "; ".join(warning_phrase(warning) for warning in warnings)
    return ReadinessBanner(
        "warning", f"{len(warnings)} readiness {noun}: {phrases} · {DEVELOPMENT_ONLY}"
    )


def category_name(category: str) -> str:
    return CATEGORY_NAMES.get(category, category.replace("_", " "))


def warning_phrase(warning: ReadinessWarning) -> str:
    return f"{category_name(warning.category)} {observed_text(warning)}"


def observed_text(warning: ReadinessWarning) -> str:
    """The observed value in readable units where the category fixes the unit."""

    if warning.category == "mains_power":
        return "on battery" if warning.observed == "offline" else f"({warning.observed})"
    if warning.category in {"external_load", "temperature"} and warning.observed.isdecimal():
        value = Decimal(warning.observed) / THOUSAND
        if warning.category == "temperature":
            return f"{value:.1f} °C"
        return f"{value:.2f}"
    return warning.observed


def observation_lines(report: ReadinessReport) -> tuple[tuple[str, str], ...]:
    load = report.load_average_milli
    temperature = report.maximum_millicelsius
    memory = report.available_memory_bytes
    return (
        ("Mains power", report.mains_status),
        (
            "Load average, 1 minute",
            f"{Decimal(load) / THOUSAND:.2f}" if load is not None else "unassessable",
        ),
        (
            "Hottest thermal zone",
            f"{Decimal(temperature) / THOUSAND:.1f} °C"
            if temperature is not None
            else "unassessable",
        ),
        (
            "Available memory",
            f"{Decimal(memory) / BYTES_PER_GIBIBYTE:.1f} GiB" if memory is not None else "unknown",
        ),
        ("Memory against the plan hint", report.memory_status),
        ("Competing clients", ", ".join(report.competing_clients) or "none seen"),
        ("Logical CPUs", str(report.logical_cpu_count)),
    )
