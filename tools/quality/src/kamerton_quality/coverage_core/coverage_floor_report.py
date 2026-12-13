"""The figures the coverage gate judges, stated one per line with integer arithmetic.

A floor whose number never appears in the logs cannot be audited, so ``coverage verify`` states
the aggregate, every registered engine and the protected canonical-reference subfloor before it
decides. Each line carries covered and total units, the floor of ``10000 * covered / total`` in
basis points, the minimum, and the verdict of the gate's own rule
``10000 * covered >= minimum * total``, which holds exactly when the stated basis points reach the
minimum. Nothing here decides: the gate's judgment and its failures are unchanged. The gate hands
its lines to ``state``; only a caller inside ``stating`` (``coverage verify``) receives them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from .coverage_source import CoverageCounts

ENGINE_MINIMUM_BASIS_POINTS = 8000
# Where stated figures go while a caller (coverage verify) listens; nothing is stated otherwise.
_SINK: ContextVar[Callable[[str], None] | None] = ContextVar("coverage_floor_sink", default=None)


def floor_line(label: str, counts: CoverageCounts, minimum_basis_points: int) -> str:
    """State one judged figure; an empty denominator is stated as such, never divided."""

    covered, total = counts.covered_units, counts.total_units
    head = f"coverage floor {label}: covered_units={covered} total_units={total}"
    if total == 0:
        return f"{head} basis_points=undefined minimum={minimum_basis_points} failed (empty)"
    verdict = "passed" if 10000 * covered >= minimum_basis_points * total else "failed"
    basis_points = 10000 * covered // total
    return f"{head} basis_points={basis_points} minimum={minimum_basis_points} {verdict}"


def floor_lines(
    engine_totals: Mapping[str, CoverageCounts],
    engine_ids: Sequence[str],
    reference: tuple[CoverageCounts, int] | None,
    components: Sequence[tuple[str, CoverageCounts, int]] = (),
) -> tuple[str, ...]:
    """State each component's own floor; no overall score can mask a component."""

    lines = [
        floor_line(f"engine {engine_id}", engine_totals[engine_id], ENGINE_MINIMUM_BASIS_POINTS)
        for engine_id in engine_ids
    ]
    if reference is not None:
        counts, minimum = reference
        lines.append(floor_line("subfloor canonical_reference", counts, minimum))
    lines.extend(
        floor_line(f"subfloor {component_id}", counts, minimum)
        for component_id, counts, minimum in components
    )
    return tuple(lines)


@contextmanager
def stating(emit: Callable[[str], None]) -> Iterator[None]:
    """Send every figure the gate states inside this block to ``emit``."""

    token = _SINK.set(emit)
    try:
        yield
    finally:
        _SINK.reset(token)


def state(lines: Iterable[str]) -> None:
    """Hand each line to the active sink, if a caller is listening."""

    emit = _SINK.get()
    if emit is not None:
        for line in lines:
            emit(line)


def disclose_mojo_not_measured(
    result: dict[str, object],
    engine_ids: Sequence[str],
    admission: Mapping[str, object] | None,
) -> None:
    """Keep the decision result distinct from zero coverage or a measured PASS."""
    if admission is None:
        return
    engines = result["engines"]
    assert isinstance(engines, list)
    measured = {row["engine_id"]: row for row in engines}
    unmeasured = {
        "engine_id": "mojo",
        "status": "not_measured",
        "counts": None,
        "reason": "tooling_unavailable",
        "recheck_date_utc": admission["recheck_date_utc"],
    }
    result["engines"] = [unmeasured if key == "mojo" else measured[key] for key in engine_ids]
    if result["engine_floor_status"] != "failed":
        result["engine_floor_status"] = "not_measured"
    aggregate = result["aggregate"]
    assert isinstance(aggregate, dict)
    aggregate.update({"scope_complete": False, "not_measured_engine_ids": ["mojo"]})
    state(
        (
            "coverage floor engine mojo: not_measured tooling_unavailable; "
            "aggregate scope incomplete",
        )
    )


__all__ = [
    "ENGINE_MINIMUM_BASIS_POINTS",
    "floor_line",
    "floor_lines",
    "state",
    "stating",
]
