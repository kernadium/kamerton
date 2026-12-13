"""Publication controls are local diagnostics, never numerical/hardware qualification."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from forward_session.time_budget.test_time_budget_report import SPREAD_INTERVAL_NS
from forward_session.time_budget.test_time_budget_report import _raw as session_raw
from jsonschema import Draft202012Validator
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.publication.census import census_record, judge_outcome, validate_census
from kamerton_benchmark.publication.diagnostics import fixed_cost, wall_time_breakdown

_DISCLOSURES = Draft202012Validator(
    json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "benchmarks/schemas/publication-assessment.schema.json"
        ).read_text()
    )["properties"]["disclosures"]
)


def _raw() -> JsonObject:
    return {
        "schema": RAW_SCHEMA,
        "decision_digests": {"MEAS-001": "a", "SCEN-001": "b"},
        "measurement_parameters": {"measurement_basis": SESSION_BASIS},
    }


def test_should_preserve_all_twenty_criteria_when_no_publication_successor_is_selected() -> None:
    # Given: syntactic unit inputs; real callers must replay the bundle before this projection.
    raw = _raw()
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "qualified",
        "measured_workload_evidence_bound": True,
        "repeatability": {"status": "matched"},
    }
    before = copy.deepcopy(report)
    # When: the current public policy projection assesses the existing diagnostic.
    assessment = assess_documents(raw, report, require_object(raw["decision_digests"], "decisions"))
    rows = [
        require_object(row, "criterion")
        for row in require_array(assessment["criteria"], "criteria")
    ]
    # Then: no future activation/observer/producer acceptance can be invented or written into it.
    assert [row["id"] for row in rows] == [f"PUB-{number:02}" for number in range(1, 21)]
    assert assessment["publishable"] is False and assessment["publication_authority"] == "none"
    assert rows[1]["code"] == "BENCH_PUBLICATION_NOT_ACTIVATED"
    assert (
        rows[6]["status"] == "passed"
    )  # Established by required ordinary replay, not this projection.
    assert report == before


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("decisions", id="decision-drift"),
        pytest.param("graph_only", id="graph-not-training"),
        pytest.param("repeatability", id="missing-repeat"),
        pytest.param("orchestration", id="not-measurement"),
    ],
)
def test_should_keep_specific_failure_when_a_required_replayed_property_is_missing(
    mutation: str,
) -> None:
    # Given: an otherwise syntactic candidate projection, not an admitted real report.
    raw = _raw()
    current = copy.deepcopy(require_object(raw["decision_digests"], "decisions"))
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "qualified",
        "measured_workload_evidence_bound": True,
        "repeatability": {"status": "matched"},
    }
    expected = {
        "decisions": "PUB-01",
        "graph_only": "PUB-06",
        "repeatability": "PUB-13",
        "orchestration": "PUB-04",
    }[mutation]
    if mutation == "decisions":
        current["MEAS-001"] = "different"
    elif mutation == "graph_only":
        report["measured_workload_evidence_bound"] = False
    elif mutation == "repeatability":
        report["repeatability"] = {"status": "not_assessed"}
    else:
        report["report_kind"] = "orchestration"
    # When: every criterion is projected, not short-circuited after the activation failure.
    assessment = assess_documents(raw, report, current)
    by_id = {
        require_object(row, "criterion")["id"]: require_object(row, "criterion")
        for row in require_array(assessment["criteria"], "criteria")
    }
    # Then: this particular omission remains visible independently of the general publication hold.
    assert by_id[expected]["status"] != "passed"
    assert assessment["publishable"] is False


@pytest.mark.parametrize(
    ("status", "outcome", "code"),
    [
        pytest.param("mismatched", "failed", "BENCH_REPEATABILITY_MISMATCHED", id="outputs-differ"),
        pytest.param(
            "not_assessed", "no_evidence", "BENCH_REPEATABILITY_UNAVAILABLE", id="nothing-compared"
        ),
    ],
)
def test_should_tell_a_mismatch_from_missing_evidence_when_repeatability_is_assessed(
    status: str, outcome: str, code: str
) -> None:
    # Given: a candidate projection whose repeats differ or had nothing comparable.
    raw = _raw()
    current = copy.deepcopy(require_object(raw["decision_digests"], "decisions"))
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "unqualified",
        "repeatability": {"status": status},
    }
    # When: every criterion is projected.
    assessment = assess_documents(raw, report, current)
    by_id = {
        require_object(row, "criterion")["id"]: require_object(row, "criterion")
        for row in require_array(assessment["criteria"], "criteria")
    }
    # Then: compared-and-different fails; nothing compared stays missing evidence.
    assert (by_id["PUB-13"]["status"], by_id["PUB-13"]["code"]) == (outcome, code)
    assert assessment["publishable"] is False


def _session_documents(*, spread: bool = False) -> tuple[JsonObject, JsonObject]:
    """A synthetic session raw and the report the real session report producer derives from it.

    With spread, one of the eight sessions is 13.9% slower: above the 0.10 precision rule.
    """
    raw = session_raw(first_interval_ns=SPREAD_INTERVAL_NS) if spread else session_raw()
    raw.update(schema=RAW_SCHEMA, decision_digests={"MEAS-001": "a", "SCEN-001": "b"})
    return raw, derive_session_report(raw, REPORT_SCHEMA, ())


def test_should_report_not_eligible_with_missing_evidence_when_a_session_result_is_assessed() -> (
    None
):
    # Given: an unqualified forward-session result, as the session report producer derives it.
    raw, report = _session_documents()
    assert report["publication_eligible"] is False
    assert report["reason"] == "inference_numerics_not_verified"
    # When: the publication projection assesses it.
    assessment = assess_documents(raw, report, require_object(raw["decision_digests"], "decisions"))
    rows = {
        require_object(row, "criterion")["id"]: require_object(row, "criterion")
        for row in require_array(assessment["criteria"], "criteria")
    }
    # Then: it is not publishable, names each unqualified criterion and keeps all disclosures.
    assert assessment["publishable"] is False and assessment["publication_authority"] == "none"
    assert rows["PUB-06"]["status"] == "failed"
    assert rows["PUB-06"]["code"] == "BENCH_WORKLOAD_UNQUALIFIED"
    assert rows["PUB-09"]["status"] == "failed"
    assert rows["PUB-09"]["code"] == "BENCH_FITNESS_UNQUALIFIED"
    assert rows["PUB-02"]["code"] == "BENCH_PUBLICATION_NOT_ACTIVATED"
    disclosures = require_object(assessment["disclosures"], "disclosures")
    assert require_object(disclosures["fixed_cost_per_run"], "cost")["status"] == "not_applicable"
    assert list(_DISCLOSURES.iter_errors(disclosures)) == []


def test_should_stay_not_eligible_with_equal_criteria_when_a_session_spread_exceeds_precision() -> (
    None
):
    # Given: a session report whose median is shown although its spread exceeds the precision rule.
    raw, report = _session_documents(spread=True)
    assert require_object(report["inference_speed"], "speed")["status"] == "observed"
    _within_raw, within_report = _session_documents()
    decisions = require_object(raw["decision_digests"], "decisions")
    # When: the publication projection assesses it and the same session within the rule.
    assessment = assess_documents(raw, report, decisions)
    within = assess_documents(_within_raw, within_report, decisions)
    # Then: it is not eligible, and no criterion reads better than for the within-rule session.
    assert report["publication_eligible"] is False
    assert assessment["publishable"] is False and assessment["publication_authority"] == "none"
    assert assessment["criteria"] == within["criteria"]


def test_should_report_fixed_cost_not_applicable_when_the_result_used_the_session_method() -> None:
    # Given: a session result, which times one RUN per fresh session.
    raw, _report = _session_documents()
    # When: the fixed-cost diagnostic reads it.
    result = fixed_cost(raw)
    # Then: it names the session method instead of inventing an intercept.
    assert result["status"] == "not_applicable"
    assert result["measurement_basis"] == SESSION_BASIS
    assert "step_count_pairs" in str(result["reason"])


def test_should_refuse_fixed_cost_when_no_session_basis_is_declared() -> None:
    # Given: a payload declaring neither forward-session nor train-session basis.
    raw: JsonObject = {"measurement_parameters": {}}
    # When: the fixed-cost diagnostic reads it.
    with pytest.raises(BenchmarkError, match="unknown explicit measurement basis") as caught:
        fixed_cost(raw)
    # Then: unknown measurement bases are refused instead of returning a fallback status.
    assert caught.value.code == "BENCH_MEAS_PHASE"


def test_should_exclude_design_cost_when_overhead_exceeds_its_diagnostic_target() -> None:
    # Given: an exact observed partition, with half the wall time spent in design runs.
    design: JsonObject = {"calibration": 200, "pilot": 100, "memory": 100, "warmup": 100}
    phases: JsonObject = {
        "initialization": 50,
        "fitness": 20,
        "ready": 10,
        "finish": 10,
        "unattributed": 10,
    }
    # When: overhead is calculated outside that design, not over total wall time.
    result = wall_time_breakdown(1000, 400, design, phases)
    # Then: the target miss is retained without changing eligibility.
    assert result["overhead_fraction_outside_design"] == "0.2"
    assert (
        result["target_status"] == "analysis_required"
        and result["target_is_eligibility_gate"] is False
    )
    with pytest.raises(BenchmarkError, match="sum exactly"):
        wall_time_breakdown(900, 400, design, phases)
    del phases["finish"]
    with pytest.raises(BenchmarkError, match="categories"):
        wall_time_breakdown(1000, 400, design, phases)


@pytest.mark.parametrize(
    "accepted", [pytest.param(True, id="accept-everything"), pytest.param(False, id="reject-wrong")]
)
def test_should_count_actual_judge_outcomes_when_a_census_finishes(accepted: bool) -> None:
    # Given: a controlled judge outcome, not a real canonical qualification claim.
    outcome = judge_outcome(SimpleNamespace(passed=True), SimpleNamespace(passed=accepted))
    # When: the complete iterator is consumed once.
    record = census_record([{"comparison_id": "role", "outcome": outcome}], {"TOL-001": "current"})
    # Then: acceptance is reported as failing sensitivity, never relabelled rejected.
    assert require_object(record["totals"], "totals")["accepted" if accepted else "rejected"] == 1
    assert record["all_rejected"] is (not accepted)
    assert validate_census(record, {"TOL-001": "current"}, {"role"}) is (not accepted)
    assert not validate_census(record, {"TOL-001": "old"}, {"role"})
    assert not validate_census(record, {"TOL-001": "current"}, {"role", "omitted"})


def test_should_emit_no_totals_when_the_census_iterator_is_interrupted() -> None:
    # Given: an iterator that stops before its declared inventory is complete.
    def interrupted() -> Iterator[JsonObject]:
        yield {"comparison_id": "role", "outcome": "rejected"}
        raise InterruptedError("interrupted")

    # When: the census attempts to consume that iterator.
    with pytest.raises(InterruptedError):
        census_record(interrupted(), {})
    # Then: no record has been returned and a missing positive control remains no evidence.
    assert (
        judge_outcome(SimpleNamespace(passed=False), SimpleNamespace(passed=False)) == "no_evidence"
    )
    with pytest.raises(BenchmarkError, match="empty census"):
        census_record([], {})
