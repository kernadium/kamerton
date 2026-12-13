"""All chart drawing of the Textual front end, in one replaceable module.

Another framework (Ratatui, a web page) draws the same presentation.charts.BarChart data; only
this module would change. Bars share a zero baseline, one series has one colour, values sit
outside the bar ends in text colour, and the median is a marked reference position.
"""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

from ..presentation.charts import BarChart

BAR_COLOUR = "#7aa2f7"
# contract: Unicode left-aligned block elements in eighths of one character cell.
EIGHTH_BLOCKS = " ▏▎▍▌▋▊▉"
EIGHTHS_PER_CELL = len(EIGHTH_BLOCKS)
# derived: wide enough that one eighth of a cell resolves under 0.5 % of the longest bar.
BAR_CELLS = 30


def bar_text(value: float, longest: float) -> str:
    eighths = round(value / longest * BAR_CELLS * EIGHTHS_PER_CELL) if longest > 0 else 0
    full_cells, remainder = divmod(eighths, EIGHTHS_PER_CELL)
    partial = EIGHTH_BLOCKS[remainder] if remainder else ""
    return ("█" * full_cells + partial).ljust(BAR_CELLS)


def draw_bar_chart(chart: BarChart) -> Text:
    longest = max(chart.values)
    label_width = max(len(label) for label in chart.labels)
    text = Text()
    text.append(f"{chart.title}\n", style="bold")
    for label, value, value_text in zip(chart.labels, chart.values, chart.value_texts, strict=True):
        text.append(f"{label.rjust(label_width)} ")
        text.append(bar_text(value, longest), style=BAR_COLOUR)
        text.append(f" {value_text}\n")
    if chart.reference is not None:
        position = round(chart.reference / longest * BAR_CELLS) if longest > 0 else 0
        marker = " " * (label_width + 1 + min(position, BAR_CELLS - 1)) + "▲ "
        text.append(marker, style="bold")
        text.append(chart.reference_text, style="dim")
    return text


class BarChartView(Static):
    """Draws one BarChart, or nothing when the cell has none."""

    def show(self, chart: BarChart | None) -> None:
        self.update(draw_bar_chart(chart) if chart is not None else "")
        self.display = chart is not None
