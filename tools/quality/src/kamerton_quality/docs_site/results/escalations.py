"""Ceiling audit checks and pre-publication output-check holds for preview results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from kamerton_benchmark.jsonio import JsonObject, require_object

_MULTIPLE_ENGINE_THRESHOLD: Final = 2


@dataclass(frozen=True, slots=True)
class CeilingAuditSummary:
    """Classified ceiling audit flags across a results roster (never overridden)."""

    escalations: tuple[str, ...]
    engine_exceeds_theoretical_rows: frozenset[tuple[str, str, str]]
    measured_exceeds_theoretical_rows: frozenset[tuple[str, str, str]]
    beaten_measured_reference_points: Mapping[tuple[str, str], tuple[str, ...]]


def audit_ceiling_rows(
    rows: Sequence[tuple[str, str, str, JsonObject | None]],
) -> CeilingAuditSummary:
    """Classify physical-limit violations, broken probes, and multi-engine reference beats."""
    escalations: list[str] = []
    engine_exceeds_theoretical: set[tuple[str, str, str]] = set()
    measured_exceeds_theoretical: set[tuple[str, str, str]] = set()
    beats_measured: dict[tuple[str, str], list[str]] = defaultdict(list)
    for engine, device, point, reference in rows:
        if reference is None:
            continue
        audit = require_object(reference["audit"], "audit")
        row_key = (engine, device, point)
        if audit.get("measured_reference_exceeds_theoretical") is True:
            escalations.append(
                f"measured_reference_exceeds_theoretical: {device} {point} ({engine})"
            )
            measured_exceeds_theoretical.add(row_key)
        if audit.get("engine_exceeds_theoretical") is True:
            escalations.append(f"engine_exceeds_theoretical: {engine} on {device} {point}")
            engine_exceeds_theoretical.add(row_key)
        if audit.get("engine_exceeds_measured_reference") is True:
            beats_measured[(device, point)].append(engine)
    beaten_points: dict[tuple[str, str], tuple[str, ...]] = {}
    for (device, point), engines in sorted(beats_measured.items()):
        if len(engines) >= _MULTIPLE_ENGINE_THRESHOLD:
            escalations.append(
                f"multiple_engines_beat_measured_reference: {device} {point} ({', '.join(engines)})"
            )
            beaten_points[(device, point)] = tuple(engines)
    return CeilingAuditSummary(
        escalations=tuple(escalations),
        engine_exceeds_theoretical_rows=frozenset(engine_exceeds_theoretical),
        measured_exceeds_theoretical_rows=frozenset(measured_exceeds_theoretical),
        beaten_measured_reference_points=beaten_points,
    )


def require_passing_output_checks(*, output_check_escalations: Sequence[str]) -> None:
    """Refuse release publication whenever output checks or declared repeatability checks fail."""
    if not output_check_escalations:
        return
    summary = "; ".join(output_check_escalations)
    raise ValueError(
        "release build refused: active output-check failures must be resolved before "
        f"publication: {summary}"
    )


__all__ = [
    "CeilingAuditSummary",
    "audit_ceiling_rows",
    "require_passing_output_checks",
]
