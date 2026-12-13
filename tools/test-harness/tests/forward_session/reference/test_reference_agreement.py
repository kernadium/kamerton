"""Cross-engine agreement is a second witness beside the reference answer."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference_agreement import cross_engine_agreement
from kamerton_benchmark.jsonio import JsonObject

from .reference_support import (
    answer_output,
    answer_weights,
    answered_root,
    moved_word,
    write_result,
)


def _agreement(tmp_path: Path, moves: tuple[int, ...]) -> JsonObject | None:
    """Engines whose final outputs are the reference answer moved by these stored steps."""
    root, _plan = answered_root(tmp_path)
    results = {
        f"route-{index}": write_result(
            tmp_path / "state",
            root,
            [(4, moved_word(answer_output(root), steps), answer_weights(root))],
            cell=f"route-{index}",
        )
        for index, steps in enumerate(moves)
    }
    return cross_engine_agreement(root, results)


@pytest.mark.parametrize(
    ("moves", "suspect", "closer"),
    [
        pytest.param((0, 0, 0), False, 0, id="all-match-the-reference"),
        pytest.param((0, 0, 12288), False, 0, id="one-engine-far-from-the-others"),
        pytest.param((1, 1, 1), False, 3, id="engines-agree-one-step-from-reference"),
        pytest.param((2, 2, 2), True, 3, id="engines-agree-two-steps-from-reference"),
        pytest.param((2, 2, 0), True, 2, id="two-of-three-agree-without-reference"),
    ],
)
def test_should_flag_the_reference_when_most_engines_agree_without_it(
    tmp_path: Path, moves: tuple[int, ...], suspect: bool, closer: int
) -> None:
    # Given: three engines' timed results on the same network, weights and input.
    # When: their agreement with each other and with the reference is derived.
    agreement = _agreement(tmp_path, moves)

    # Then: the reference is suspect only when most engines agree more than one step from it.
    assert agreement is not None
    assert (agreement["reference_suspect"], agreement["closer_engine_count"]) == (suspect, closer)
    assert agreement["engine_count"] == len(moves)


def test_should_report_each_engine_distance_from_the_median_when_one_engine_strays(
    tmp_path: Path,
) -> None:
    # Given: two engines matching the reference and one moved far from it.
    # When: the agreement is derived.
    agreement = _agreement(tmp_path, (0, 0, 12288))

    # Then: only the straying engine is away from the engines' median.
    assert agreement is not None
    distances = agreement["from_median"]
    assert isinstance(distances, dict)
    assert distances["route-0"] == distances["route-1"] == 0.0
    assert float(str(distances["route-2"])) > 0.0


def test_should_derive_no_agreement_when_fewer_than_three_engines_ran(tmp_path: Path) -> None:
    # Given: only two engines' results.
    # When: their agreement is asked for.
    agreement = _agreement(tmp_path, (0, 2))

    # Then: a median of two cannot say which is wrong, so none is derived.
    assert agreement is None
