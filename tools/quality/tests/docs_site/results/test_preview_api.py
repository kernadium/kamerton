"""Bounded explicit reference queries; static documentation never trains a dataset."""

from __future__ import annotations

from typing import cast

import pytest
from kamerton_benchmark.jsonio import JsonObject
from kamerton_quality.docs_site.preview_api import SERVICE_SCRIPT, answer_query, with_service

_EXAMPLE_STEP_COUNT = 8


def test_should_reproduce_initialization_when_the_same_explicit_seed_is_requested() -> None:
    # Given: an explicit educational query, not an implicit build operation.
    query = {"operation": ["initialization"], "seed": ["0x123"]}
    # When: the canonical owner evaluates the same seed twice.
    first, second = answer_query(query), answer_query(query)
    # Then: all displayed values reproduce and qualification remains unclaimed.
    assert first == second
    assert first["seed"] == "0x0000000000000123"
    assert first["qualification"] == "not_claimed"
    assert first["weights"] != answer_query({**query, "seed": ["0x456"]})["weights"]


def test_should_capture_actual_updates_when_a_bounded_graph_query_is_explicit() -> None:
    # Given: one fictional row and an explicit current Muon variant.
    query = {
        "operation": ["graph"],
        "mode": ["bf16"],
        "optimizer": ["muon_hybrid32"],
        "rate": ["0.02"],
        "batch": ["1"],
    }
    # When: the production read-only educational operation runs.
    result = answer_query(query)
    # Then: actual traces and eight state updates exist, not interpolated values.
    assert result["batch_size"] == 1
    assert len(cast(list[object], result["history"])) == _EXAMPLE_STEP_COUNT
    first = cast(list[JsonObject], result["history"])[0]
    assert first["optimizer_state_after"]
    assert result["frames"]


@pytest.mark.parametrize(
    "query",
    [
        pytest.param({"operation": ["initialization"], "seed": ["-1"]}, id="negative-seed"),
        pytest.param({"operation": ["initialization"], "seed": [str(1 << 64)]}, id="seed-overflow"),
        pytest.param({"operation": ["initialization"], "seed": ["1", "2"]}, id="duplicate-field"),
        pytest.param(
            {"operation": ["initialization"], "seed": ["1"], "path": ["x"]}, id="extra-field"
        ),
        pytest.param({"operation": ["unknown"]}, id="unknown-operation"),
        pytest.param(
            {
                "operation": ["graph"],
                "mode": ["fp32"],
                "optimizer": ["adamw32"],
                "rate": ["nan"],
                "batch": ["2"],
            },
            id="nonfinite-rate",
        ),
        pytest.param(
            {
                "operation": ["graph"],
                "mode": ["fp32"],
                "optimizer": ["adamw32"],
                "rate": ["0.01"],
                "batch": ["100"],
            },
            id="unbounded-batch",
        ),
    ],
)
def test_should_refuse_unbounded_queries_when_the_local_api_receives_invalid_inputs(
    query: dict[str, list[str]],
) -> None:
    # Given: a query outside the closed educational operation contract.
    # When: the same validator used by the localhost handler evaluates it.
    # Then: the query is refused.
    with pytest.raises(ValueError):
        answer_query(query)
    # Then: no arbitrary model, file or training job has been admitted.


def test_should_add_the_local_service_only_when_the_preview_serves_a_page() -> None:
    # Given: a built page with its data scripts.
    page = b'<head></head><body><script src="assets/data/glossary.1.js"></script></body>'
    # When: the preview server serves it.
    served = with_service(page)
    # Then: the preview-only service script comes first; the built page itself never fetches.
    assert served == (
        b'<head></head><body><script src="/__preview/service.js"></script>\n'
        b'<script src="assets/data/glossary.1.js"></script></body>'
    )
    assert b"fetch(" not in page and b"fetch(" in SERVICE_SCRIPT
