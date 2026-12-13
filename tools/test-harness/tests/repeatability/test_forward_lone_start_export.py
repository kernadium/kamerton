"""Export of forward points whose repeatability is not_assessed because a start has no partner.

Each forward start decides its own warm-up length (MEAS-001 clause 10), so a start can complete
more work than the others and stand alone in its cohort; a point stopped by a limit can have a
single timed start. These cases check that such a point keeps its time with no repeatability label
only when the scored starts re-derive the report's lone start.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference.words import REPEATABILITY_FINAL_FORWARD_OUTPUT
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_STARTS_DIFFERENT_RESULTS,
)
from kamerton_benchmark.publication.public_rows.validation import validate_public_result
from kamerton_benchmark.repeatability.assessment import apply_report_repeatability
from publication.test_public_result_bundle_export import ROOT, _install_bundle_fixture
from publication.test_public_result_method_labels import (
    _ForwardFixtureSpec,
    _multi_start_forward_bundle,
)
from publication.test_repeatability_code_defects import (
    _attach_fingerprints,
    _stub_authenticated_capabilities,
)


def _forward_bundle_with_work(
    digests: tuple[str, ...], counts: tuple[int, ...]
) -> tuple[str, str, JsonObject, JsonObject]:
    plan_id, profile, raw, report = _multi_start_forward_bundle()
    _attach_fingerprints(
        raw, session_key="forward_session", verb="forward", digests=digests, counts=counts
    )
    raw["report_kind"] = "benchmark"
    report["reason"] = "inference_numerics_not_verified"
    apply_report_repeatability(report, raw)
    return plan_id, profile, raw, report


def _cohort_sizes(report: JsonObject) -> list[int]:
    cohorts = require_array(require_object(report["repeatability"], "rep")["cohorts"], "cohorts")
    return sorted(
        len(require_array(require_object(cohort, "cohort")["execution_ids"], "ids"))
        for cohort in cohorts
    )


def test_should_keep_forward_time_without_label_when_one_start_did_unequal_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete 3-start forward bundle on a repeatable route whose middle start warmed
    # up one round longer, so it completed more work and has no equal-work start to compare
    # with; all three final outputs are identical.
    bundle = tmp_path / "fwd-rep-unequal-work"
    plan_id, profile, raw, report = _forward_bundle_with_work(("a" * 64,) * 3, (60, 61, 60))
    assert require_object(report["repeatability"], "rep")["status"] == "not_assessed"
    assert _cohort_sizes(report) == [1, 2]
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    _stub_authenticated_capabilities(
        monkeypatch, require_object(report["requested_execution"], "exec"), "repeatable"
    )
    # When: exporting the forward row without allow_failed_checks.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the row keeps its time with no label and no repeatability record, and validates.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert "labels" not in measurements
    assert measurements["median"] is not None
    assert require_object(row["output_check"], "output_check")["repeatability"] is None
    validate_public_result(row, root=ROOT)


def _forge_not_assessed(report: JsonObject, raw: JsonObject) -> None:
    report["repeatability"] = {
        **require_object(report["repeatability"], "rep"),
        "status": "not_assessed",
    }
    report["reason"] = "inference_numerics_not_verified; repeatability_not_assessed"
    del raw  # the scored starts keep their equal-work fingerprints


def _drop_middle_fingerprint(report: JsonObject, raw: JsonObject) -> None:
    session = require_object(raw["forward_session"], "session")
    middle = require_object(require_array(session["intervals"], "intervals")[1], "interval")
    del require_object(middle["sample"], "sample")["repeatability_fingerprint"]
    apply_report_repeatability(report, raw)


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(_forge_not_assessed, id="not-assessed-claimed-for-comparable-starts"),
        pytest.param(_drop_middle_fingerprint, id="missing-start-evidence"),
    ],
)
def test_should_refuse_forward_not_assessed_when_no_lone_start_is_re_derived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: Callable[[JsonObject, JsonObject], None],
) -> None:
    # Given: a complete 3-start forward bundle whose starts did equal work with equal outputs,
    # then a not_assessed report that the scored starts do not re-derive as a lone start.
    bundle = tmp_path / "fwd-rep-not-split"
    plan_id, profile, raw, report = _forward_bundle_with_work(("a" * 64,) * 3, (60, 60, 60))
    tamper(report, raw)
    assert require_object(report["repeatability"], "rep")["status"] == "not_assessed"
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    _stub_authenticated_capabilities(
        monkeypatch, require_object(report["requested_execution"], "exec"), "repeatable"
    )
    # When: exporting the forward row without allow_failed_checks.
    with pytest.raises(BenchmarkError, match="not covered by preview label") as refusal:
        public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the unexplained not_assessed is refused, never published as a split.
    assert "repeatability_not_assessed" in str(refusal.value)


def test_should_label_forward_mismatch_when_a_differing_pair_sits_beside_a_lone_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a repeatable-route forward bundle whose first two starts did equal work with
    # different outputs while the third completed more work.
    bundle = tmp_path / "fwd-rep-mismatch-and-lone"
    plan_id, profile, raw, report = _forward_bundle_with_work(
        ("a" * 64, "b" * 64, "a" * 64), (60, 60, 61)
    )
    assert require_object(report["repeatability"], "rep")["status"] == "mismatched"
    assert _cohort_sizes(report) == [1, 2]
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    _stub_authenticated_capabilities(
        monkeypatch, require_object(report["requested_execution"], "exec"), "repeatable"
    )
    # When: exporting the forward row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the mismatch path wins: the time stays with starts_gave_different_results and a
    # mismatched record over the two comparable starts.
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["labels"] == [LABEL_STARTS_DIFFERENT_RESULTS]
    assert require_object(row["output_check"], "output_check")["repeatability"] == {
        "status": "mismatched",
        "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
        "repeat_count": 2,
        "declared_repeatable": True,
    }
    validate_public_result(row, root=ROOT)


def test_should_refuse_partial_forward_not_assessed_when_start_evidence_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a forward point stopped by its scored-run budget after one interval of nine, whose
    # start carries no repeatability fingerprint, so no lone start can be re-derived.
    bundle = tmp_path / "fwd-partial-no-evidence"
    plan_id, profile, raw, report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=((600_000_000_000,),),
        )
    )
    raw["report_kind"] = "benchmark"
    report["precision"] = None
    report["reason"] = (
        "inference_numerics_not_verified; scored_outside_plan_limits; "
        "limit_scored_run_budget_seconds; measured_intervals_1_of_9"
    )
    apply_report_repeatability(report, raw)
    assert require_object(report["repeatability"], "rep")["cohorts"] == []
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: exporting the forward row without allow_failed_checks.
    with pytest.raises(BenchmarkError, match="not covered by preview label") as refusal:
        public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the partial stop explains the missing intervals, never the missing evidence.
    assert "repeatability_not_assessed" in str(refusal.value)
