"""Drawing chart data in the Textual front end's one chart module."""

from __future__ import annotations

from kamerton_benchmark_tui.presentation.charts import BarChart
from kamerton_benchmark_tui.textual_frontend.charts import BAR_CELLS, bar_text, draw_bar_chart

TWO_PAIRS = BarChart(
    title="Step estimate per adjacent pair (signed_step_estimate_ns)",
    unit="s",
    labels=("pair 0", "pair 1"),
    values=(2.5, 2.8),
    value_texts=("2.5 s", "2.8 s"),
    reference=2.65,
    reference_text="median 2.65 s",
)


def test_should_fill_the_whole_bar_when_the_value_is_the_longest() -> None:
    # Given:
    longest = 2.8

    # When:
    bar = bar_text(longest, longest)

    # Then:
    assert bar == "█" * BAR_CELLS


def test_should_end_a_shorter_bar_in_eighths_when_it_is_proportional_to_the_longest() -> None:
    # Given: 2.5 / 2.8 of 30 cells is 26.79 cells, 214 eighths
    value, longest = 2.5, 2.8

    # When:
    bar = bar_text(value, longest)

    # Then:
    assert bar.rstrip() == "█" * 26 + "▊"


def test_should_label_values_outside_the_bars_and_mark_the_median_when_drawing() -> None:
    # Given:
    chart = TWO_PAIRS

    # When:
    lines = draw_bar_chart(chart).plain.splitlines()

    # Then:
    assert lines[0] == chart.title
    assert lines[1].startswith("pair 0 ")
    assert lines[1].endswith(" 2.5 s")
    assert lines[2].endswith(" 2.8 s")
    median_column = lines[3].index("▲")
    assert median_column == len("pair 0 ") + round(2.65 / 2.8 * BAR_CELLS)
    assert lines[3].endswith("median 2.65 s")
