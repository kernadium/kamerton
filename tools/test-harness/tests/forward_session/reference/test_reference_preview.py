"""The results page states each timed result's reference check in plain words."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference_agreement import cross_engine_agreement
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.preview.preview_page import COVERAGE_LINE, render_preview_page
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.preview.preview_routes import Network, Route

from .reference_support import (
    answer_output,
    answer_weights,
    answered_root,
    check_result,
    moved_word,
    write_result,
)


def _page(
    record: JsonObject | None, agreements: dict[str, JsonObject] | None, *, route_id: str = "tiny"
) -> str:
    report: JsonObject = {
        "reason": "inference_numerics_not_verified",
        "inference_speed": {"status": "observed", "median_ns": "1000000"},
        "precision": None,
        "forward_session": {"outcome": "scored", "limit_reason": None},
        "route_identity": {"source_commit": None, "source_tree": "0" * 40},
    }
    cells = {(route_id, "Network 1"): Cell(report, 1, None, None, record)}
    route = Route(route_id, "Rust", "Tiny", "CPU", 0)
    return render_preview_page([route], [Network("Network 1", "network")], cells, agreements)


def _row_of(page: str) -> str:
    return next(line for line in page.splitlines() if line.startswith("| Tiny |"))


def _cell_text(record: JsonObject | None) -> str:
    return _row_of(_page(record, None))


@pytest.mark.parametrize(
    ("steps", "words"),
    [
        pytest.param(
            0,
            "Network 1: matches the reference exactly (4 values compared); no tolerance: "
            "TOL-001 gives no tolerance because no engine elementary-function envelope is admitted",
            id="identical",
        ),
        pytest.param(
            1, "(1 step of the stored type) (4 values compared); no tolerance", id="one-step"
        ),
    ],
)
def test_should_show_the_reference_check_in_plain_words_when_a_result_has_one(
    tmp_path: Path, steps: int, words: str
) -> None:
    # Given: a real check record of a timed result.
    root, _plan = answered_root(tmp_path)
    output = moved_word(answer_output(root), steps)
    record = check_result(root, tmp_path, [(4, output, answer_weights(root))])

    # When: the results page is rendered.
    row = _cell_text(record)

    # Then: the row says what was compared and how far it is from the reference.
    assert words in row
    assert "outputs not checked against the reference" not in row


def test_should_say_how_many_values_were_compared_when_no_check_was_recorded() -> None:
    # Given: a timed result with no reference check beside it.
    unchecked: JsonObject | None = None

    # When: the results page is rendered.
    row = _cell_text(unchecked)

    # Then: the row says outputs were not checked, and that no value was compared.
    assert "outputs not checked against the reference (0 values compared)" in row


def test_should_state_what_the_check_covers_when_the_page_is_rendered() -> None:
    # Given: a page with one shown result and no check.
    # When: the page is rendered.
    page = _page(None, None)

    # Then: the page says the check covers the forward pass only.
    assert COVERAGE_LINE in page.splitlines()


def test_should_flag_a_suspect_reference_on_the_page_when_engines_agree_without_it(
    tmp_path: Path,
) -> None:
    # Given: three engines agreeing two stored steps away from the reference.
    root, _plan = answered_root(tmp_path)
    moved = moved_word(answer_output(root), 2)
    results = {
        f"route-{index}": write_result(
            tmp_path / "state", root, [(4, moved, answer_weights(root))], cell=f"route-{index}"
        )
        for index in range(3)
    }
    agreement = cross_engine_agreement(root, results)
    assert agreement is not None

    # When: the page is rendered for one of them.
    page = _page(None, {"Network 1": agreement}, route_id="route-0")

    # Then: both the page and the row say the reference is suspect.
    assert "- Network 1: reference suspect: 3 of 3 engines agree" in page
    assert "same as the median of 3 engines; reference suspect" in _row_of(page)
