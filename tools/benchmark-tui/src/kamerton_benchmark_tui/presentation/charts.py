"""Chart data, prepared without a UI framework so any front end can draw it.

A chart here is one series of magnitudes on a zero baseline: bar lengths compare exactly,
and a small spread looks small. Values are the harness's own numbers rescaled to one display
unit; nothing is recomputed. Drawing belongs to the front end (textual_frontend/charts.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from ..machine_interface.results import CellResult
from .numbers import display_scale, significant

# derived: a chart of one bar is not a chart; one estimate is shown as its number instead.
MINIMUM_BARS = 2


@dataclass(frozen=True)
class BarChart:
    title: str
    unit: str
    labels: tuple[str, ...]
    values: tuple[float, ...]
    value_texts: tuple[str, ...]
    reference: float | None
    reference_text: str


def pair_estimate_chart(cell: CellResult) -> BarChart | None:
    """The per-pair step estimates behind a cell's precision decision, or None.

    None when fewer than two estimates exist, when an estimate is not a decimal, or when one is
    not positive: a zero-baseline bar cannot show a negative estimate honestly, and the
    precision rule itself requires positive estimates.
    """

    if len(cell.pair_estimates_ns) < MINIMUM_BARS or cell.precision is None:
        return None
    try:
        estimates = [Decimal(text) for text in cell.pair_estimates_ns]
        median = Decimal(cell.precision.median_ns)
    except InvalidOperation:
        return None
    if any(estimate <= 0 for estimate in estimates):
        return None
    scale, unit = display_scale(median)
    return BarChart(
        title="Step estimate per adjacent pair (signed_step_estimate_ns)",
        unit=unit,
        labels=tuple(f"pair {index}" for index in range(len(estimates))),
        values=tuple(float(estimate / scale) for estimate in estimates),
        value_texts=tuple(f"{significant(str(estimate / scale))} {unit}" for estimate in estimates),
        reference=float(median / scale),
        reference_text=f"median {significant(str(median / scale))} {unit}",
    )
