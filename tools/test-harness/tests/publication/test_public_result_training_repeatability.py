"""Public row projection and eligibility tests for training repeatability outcomes."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.public_rows.checks import check_preview_eligibility
from kamerton_benchmark.publication.public_rows.export import (
    TrainingResultRequest,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    REPEATABILITY_FULL_STATE,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
)
from kamerton_benchmark.time_budget.time_budget_core import (
    did_not_finish_within_budget_text,
)

from publication.test_public_result_bundle_export import ROOT, _install_bundle_fixture
from publication.test_public_result_method_labels import (
    _extract_times_from_report,
    _multi_start_training_bundle,
    _TrainFixtureSpec,
)

_TRAIN_SCORED_BUDGET_SECONDS = 900

_PARTIAL_NOT_ASSESSED_REASON = (
    "training_numerics_not_verified; scored_outside_plan_limits; "
    "limit_scored_run_budget_seconds; measured_intervals_3_of_9; "
    "repeatability_not_assessed"
)


def _export_training_fixture(
    monkeypatch: pytest.MonkeyPatch,
    bundle: Path,
    spec: _TrainFixtureSpec,
    *,
    reason: str | None = None,
    repeatability_status: str | None = None,
) -> JsonObject:
    route_id, profile, raw, report = _multi_start_training_bundle(spec)
    if spec.outcome == "scored_outside_plan_limits":
        report["precision"] = None
    if repeatability_status is not None:
        report["repeatability"] = {"status": repeatability_status}
    if reason is not None:
        report["reason"] = reason
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(
        "kamerton_benchmark.publication.public_rows.export.extract_training_step_times",
        _extract_times_from_report,
    )
    return public_training_result_row(TrainingResultRequest(ROOT, bundle, route_id, profile))


def test_should_export_repeatability_mismatch_and_not_assessed_with_declared_flag_when_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: declared-repeatable mismatch, non-repeatable mismatch, and <2 comparable starts.
    decl_row = _export_training_fixture(
        monkeypatch,
        tmp_path / "decl-mismatch",
        _TrainFixtureSpec(
            digests=("a" * 64, "b" * 64, "a" * 64),
            completed_steps=(100, 100, 100),
            declared_repeatable=True,
            outcome="scored_unqualified",
        ),
        reason=(
            "training_numerics_not_verified; declared_repeatability_mismatch; scored_unqualified"
        ),
        repeatability_status="mismatched",
    )
    nondecl_row = _export_training_fixture(
        monkeypatch,
        tmp_path / "nondecl-mismatch",
        _TrainFixtureSpec(
            digests=("a" * 64, "b" * 64, "c" * 64),
            completed_steps=(100, 100, 100),
            declared_repeatable=False,
        ),
    )
    # When: exporting a partial bundle with <2 comparable starts carrying repeatability_not_assessed
    un_row = _export_training_fixture(
        monkeypatch,
        tmp_path / "not-assessed",
        _TrainFixtureSpec(
            digests=("a" * 64, "b" * 64),
            completed_steps=(100, 70),
            declared_repeatable=True,
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=((140_000_000_000, 141_000_000_000), (142_000_000_000,)),
        ),
        reason=_PARTIAL_NOT_ASSESSED_REASON,
        repeatability_status="not_assessed",
    )
    # Then: declared mismatch marks declared_repeatable for owner escalation; <2 is not_assessed.
    assert decl_row["outcome"] == "preview"
    assert require_object(decl_row["measurements"], "m")["labels"] == [
        LABEL_STARTS_DIFFERENT_RESULTS
    ]
    assert require_object(decl_row["output_check"], "oc")["repeatability"] == {
        "status": "mismatched",
        "scope": REPEATABILITY_FULL_STATE,
        "repeat_count": 3,
        "declared_repeatable": True,
    }
    assert nondecl_row["outcome"] == "preview"
    assert "labels" not in require_object(nondecl_row["measurements"], "m")
    assert require_object(nondecl_row["output_check"], "oc")["repeatability"] == {
        "status": "mismatched",
        "scope": REPEATABILITY_FULL_STATE,
        "repeat_count": 3,
    }
    assert un_row["outcome"] == "preview"
    assert require_object(un_row["measurements"], "m")["labels"] == [LABEL_PARTIAL]
    assert require_object(un_row["output_check"], "oc")["repeatability"] == {
        "status": "not_assessed",
        "scope": REPEATABILITY_FULL_STATE,
        "repeat_count": 0,
    }


def test_should_admit_unassessed_repeatability_only_when_training_lacks_comparable_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: 1-start partial training and 0-interval budget-stopped training with unassessed repeats
    one_start_row = _export_training_fixture(
        monkeypatch,
        tmp_path / "one-start-partial",
        _TrainFixtureSpec(
            digests=("c" * 64,),
            completed_steps=(11,),
            declared_repeatable=True,
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=((15_813_728_603, 15_801_592_989, 16_558_168_720),),
        ),
        reason=_PARTIAL_NOT_ASSESSED_REASON,
        repeatability_status="not_assessed",
    )
    _rid, _prof, dnf_raw, dnf_rep = _multi_start_training_bundle(
        _TrainFixtureSpec(
            digests=(),
            completed_steps=(),
            declared_repeatable=True,
            outcome="unmeasurable_within_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=(),
        )
    )
    budget_text = did_not_finish_within_budget_text(_TRAIN_SCORED_BUDGET_SECONDS)
    dnf_rep["training_speed"] = {"status": "not_measured", "reason": budget_text}
    dnf_rep["repeatability"] = {"status": "not_assessed"}
    dnf_rep["reason"] = (
        f"training_numerics_not_verified; unmeasurable_within_plan_limits; "
        f"{budget_text}; repeatability_not_assessed"
    )
    # When: checking preview eligibility on the 0-interval budget-stopped bundle
    dnf_elig = check_preview_eligibility(
        {"publishable": False, "criteria": [{"id": "PUB-06", "status": "failed", "code": "X"}]},
        dnf_raw,
        dnf_rep,
        "ordinary_train_session_completed_work_v1",
    )
    # Then: both 1-start partial and 0-interval DNF admit; >=2 comparable starts still refuse
    assert one_start_row["outcome"] == "preview"
    assert require_object(one_start_row["measurements"], "m")["labels"] == [LABEL_PARTIAL]
    assert require_object(one_start_row["output_check"], "oc")["repeatability"] == {
        "status": "not_assessed",
        "scope": REPEATABILITY_FULL_STATE,
        "repeat_count": 0,
    }
    assert dnf_elig.failed_reason == DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON
    assert dnf_elig.budget_seconds == _TRAIN_SCORED_BUDGET_SECONDS
    with pytest.raises(BenchmarkError) as err_comparable:
        _export_training_fixture(
            monkeypatch,
            tmp_path / "bogus-not-assessed",
            _TrainFixtureSpec(
                digests=("a" * 64, "a" * 64),
                completed_steps=(100, 100),
                declared_repeatable=True,
                outcome="scored_outside_plan_limits",
                limit_reason="scored_run_budget_seconds",
                interval_durations=((140_000_000_000, 141_000_000_000), (142_000_000_000,)),
            ),
            reason=_PARTIAL_NOT_ASSESSED_REASON,
            repeatability_status="not_assessed",
        )
    assert err_comparable.value.code == "BENCH_PUBLICATION_INELIGIBLE"
