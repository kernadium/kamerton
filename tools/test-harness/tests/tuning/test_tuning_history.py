"""New retained-history links and common-warm controls; no execution or timing evidence."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.tuning.tuning_history import verify_selection_history
from kamerton_benchmark.tuning.tuning_plan import common_warm_work

_LATER_COMMON_WORK = 6


def _arm(identity: str) -> JsonObject:
    return {"source": {"test_only_tree": identity}, "engine_identity": identity}


def _retained(root: Path, name: str, declaration: JsonObject) -> JsonObject:
    directory = root / "comparisons" / name
    directory.mkdir(parents=True)
    (directory / "declaration.json").write_bytes(canonical_json_bytes(declaration))
    (directory / "complete.json").write_bytes(
        canonical_json_bytes({"declaration": file_record(root, directory / "declaration.json")})
    )
    return file_record(root, directory / "complete.json")


@pytest.mark.parametrize(
    "mutation",
    [None, "law", "missing_before", "source", "duplicate", "tampered", "final_count"],
    ids=[
        "case-0-none",
        "case-1-law",
        "case-2-missing-before",
        "case-3-source",
        "case-4-duplicate",
        "case-5-tampered",
        "case-6-final-count",
    ],
)
def test_should_authenticate_retained_history_and_require_a_fresh_larger_finalist_when_checked(
    tmp_path: Path,
    mutation: str | None,
) -> None:
    # Given: exact completion/declaration artifacts and replayed synthetic results.
    before: JsonObject = {
        "contract": {"test_only_law": "v2"},
        "tuning": {"purpose": "before"},
        "arms": {"baseline": _arm("before"), "change": _arm("before")},
    }
    screen: JsonObject = {
        **before,
        "tuning": {"purpose": "screen"},
        "arms": {"baseline": _arm("before"), "change": _arm("candidate")},
    }
    before_reference = _retained(tmp_path, "before", before)
    screen_reference = _retained(tmp_path, "screen", screen)
    judgement = tmp_path / "comparisons/screen/judgement.json"
    judgement.write_bytes(canonical_json_bytes({"judgement": {"action": "keep"}}))
    declaration: JsonObject = {
        **screen,
        "tuning": {
            "purpose": "confirm",
            "baseline_selection": "frozen_before",
            "minimum_scored_blocks": 5,
            "selection_history": [before_reference, screen_reference],
        },
    }

    def replay(directory: Path) -> JsonObject:
        return {
            "mode": "tuning_v1",
            "result": {
                "complete_frozen_score": True,
                "fitness_checks_passed": True,
                "block_count": 4,
            },
            "engineering_judgement": file_record(tmp_path, judgement)
            if directory.name == "screen"
            else None,
        }

    tuning = require_object(declaration["tuning"], "tuning")
    if mutation == "law":
        declaration["contract"] = {"test_only_law": "v1"}
    elif mutation == "missing_before":
        tuning["selection_history"] = [screen_reference]
    elif mutation == "source":
        declaration["arms"] = {"baseline": _arm("other_before"), "change": _arm("candidate")}
    elif mutation == "duplicate":
        tuning["selection_history"] = [
            before_reference,
            before_reference,
            screen_reference,
        ]
    elif mutation == "tampered":
        (tmp_path / str(before_reference["path"])).write_bytes(b"{}")
    elif mutation == "final_count":
        tuning["minimum_scored_blocks"] = 4
    # When: only exact same-law/source history plus a predeclared larger finalist is admitted.
    # Then: the assertion checks this exact declared outcome.
    if mutation is None:
        verify_selection_history(tmp_path, declaration, replay)
    else:
        with pytest.raises(BenchmarkError):
            verify_selection_history(tmp_path, declaration, replay)


def test_should_synchronize_when_later_common_stability_exists_in_finite_prefix() -> None:
    # Given: both arms first stabilize at different places, then overlap at W6 within prefix L6.
    left: JsonObject = {"first_stable_work": 3, "stable_work_counts": [3, 4, 6]}
    right: JsonObject = {"first_stable_work": 5, "stable_work_counts": [5, 6]}
    # When: select common W6 before scoring, rather than unequal W or an unnecessary refusal.
    # Then: the assertion checks this exact declared outcome.
    assert common_warm_work([left, right]) == _LATER_COMMON_WORK
