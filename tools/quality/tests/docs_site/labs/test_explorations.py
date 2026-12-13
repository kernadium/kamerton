"""Actual current-reference observations for explicitly requested fictional demonstrations."""

from __future__ import annotations

from typing import cast

import numpy as np
from kamerton_benchmark.jsonio import JsonObject
from kamerton_quality.docs_site.explorations import _dip, landscape
from kamerton_quality.docs_site.muon_examples import muon_example
from kamerton_quality.docs_site.preview_api import answer_query

_DEMO_STEPS = 64
_GRID_POINTS = 81
_KERNEL_STORES = 6


def test_should_capture_kernel_stores_when_the_muon_view_is_generated() -> None:
    # Given: the real kernel helpers, not a browser copy of the optimizer formula.
    # When: their educational observation runs, including comparison to the public owner.
    record = muon_example()
    frames = cast(list[JsonObject], record["frames"])
    # Then: normalized input and all five iterations carry exact binary32 storage words.
    assert len(frames) == _KERNEL_STORES
    assert all(len(bytes.fromhex(cast(str, frame["binary32_hex"]))) == 4 * 4 for frame in frames)
    assert "not_engine" in cast(str, record["scope"])


def test_should_keep_dip_derivatives_explicit_when_a_synthetic_landscape_is_selected() -> None:
    # Given: a point inside a stated artificial dip, separately from the network equation.
    horizontal, vertical, depth, width = 0.4, -0.3, 0.5, 1.0
    # When: the illustrative derivative is compared with a central finite difference.
    value, first, second = _dip(horizontal, vertical, depth, width)
    increment = 1e-6
    horizontal_difference = (
        _dip(horizontal + increment, vertical, depth, width)[0]
        - _dip(horizontal - increment, vertical, depth, width)[0]
    ) / (2 * increment)
    vertical_difference = (
        _dip(horizontal, vertical + increment, depth, width)[0]
        - _dip(horizontal, vertical - increment, depth, width)[0]
    ) / (2 * increment)
    # Then: the derivative belongs only to this disclosed artificial teaching term.
    assert value < 0
    np.testing.assert_allclose([first, second], [horizontal_difference, vertical_difference])
    assert _dip(9, 9, depth, width) == (0, 0, 0)


def test_should_record_actual_surface_updates_when_the_landscape_is_explicitly_requested() -> None:
    # Given: an explicit q8 Muon request and a disclosed synthetic dip.
    # When: current canonical graph, gradient and optimizer owners evaluate it.
    record = landscape("muon_hybrid_blockwise8bit", 0.01, 0.4, 1)
    # Then: sampled surface, path, actual network loss and artificial term stay distinct.
    assert len(cast(list[object], record["surface"])) == _GRID_POINTS
    path = cast(list[JsonObject], record["path"])
    assert len(path) == _DEMO_STEPS and record["qualification"] == "not_claimed"
    for point in path:
        assert point["displayed_sum"] == cast(float, point["network_loss"]) + cast(
            float, point["artificial_dip"]
        )


def test_should_keep_unseen_grid_truth_unavailable_when_a_longer_fictional_fit_is_requested() -> (
    None
):
    # Given: a bounded explicit request, not automatic training during build or page load.
    # When: the real local operation fits the same two fictional rows for 64 updates.
    record = answer_query(
        {"operation": ["learning-map"], "optimizer": ["adamw32"], "rate": ["0.03"]}
    )
    # Then: before/after predictions exist but no unseen target, accuracy or passmark is invented.
    assert record["steps"] == _DEMO_STEPS
    assert record["qualification"] == "not_claimed"
    assert record["grid_truth"] == "not_defined_no_holdout_accuracy_or_passmark"
    assert len(cast(list[object], cast(JsonObject, record["after"])["prediction"])) == _GRID_POINTS
