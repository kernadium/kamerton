"""Synthetic bound-reference controls, never actual route or paired-cost evidence."""

from __future__ import annotations

import copy

import pytest
from benchmark_replay_support import _reference
from benchmark_replay_support import synthetic_execution as _execution
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.repeatability.assessment import (
    assess_fingerprints,
    assess_samples,
    execution_fingerprint,
    gate_tuning_result,
    observed_invocation,
)


def _observed(ordinal: int) -> JsonObject:
    return observed_invocation(ordinal * 100 + 1, ordinal * 100 + 99, {"request_id": ordinal})


def _fingerprint(ordinal: int) -> JsonObject:
    return execution_fingerprint(*_execution(ordinal), 2, _observed(ordinal))


def test_should_compare_bound_outputs_when_only_invocation_ids_and_locator_paths_differ() -> None:
    # Given: two separate ordinary requests with identical complete semantic inputs.
    first = _fingerprint(0)
    binding, request, report = _execution(1)
    require_object(require_array(request["inputs"], "inputs")[0], "input")["path"] = "other/input"
    require_object(require_array(report["outputs"], "outputs")[0], "output")["path"] = (
        "other/output"
    )
    require_array(report["outputs"], "outputs").reverse()
    report["request_sha256"] = sha256_bytes(canonical_json_bytes(request))
    # When: only metadata for the already-bound references is compared.
    result = assess_fingerprints(
        [first, execution_fingerprint(binding, request, report, 2, _observed(1))]
    )
    # Then: volatile request IDs/paths do not hide the observed exact role/type/content match.
    assert result["status"] == "matched" and result["fix_required"] is False
    assert result["required_target"] == "repeatable"
    assert require_object(result["cost_exception"], "cost")["status"] == "not_assessed"


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("state", id="different-starting-state"),
        pytest.param("seed", id="different-seed"),
        pytest.param("order", id="different-input-order"),
        pytest.param("count", id="different-work-count"),
        pytest.param("source", id="different-source"),
        pytest.param("runtime", id="different-runtime"),
        pytest.param("environment", id="different-autotuning"),
        pytest.param("device", id="different-device"),
    ),
)
def test_should_leave_unlike_work_unassessed_when_one_cohort_identity_changes(defect: str) -> None:
    # Given: a distinct request whose inputs or selected source/runtime differ in one way.
    first = _fingerprint(0)
    binding, request, report = _execution(1)
    count = 2
    if defect == "state":
        require_object(require_array(request["inputs"], "inputs")[0], "input")["sha256"] = "9" * 64
    elif defect == "seed":
        require_object(request["configuration"], "configuration")["seed"] = "124"
    elif defect == "order":
        require_array(request["inputs"], "inputs").reverse()
    elif defect == "count":
        count = 3
    elif defect == "source":
        binding["source_tree"] = "f" * 40
    elif defect == "runtime":
        require_object(binding["build_configuration"], "build")["runtime_version"] = "other"
    elif defect == "environment":
        require_object(binding["environment"], "environment")["PINNED_AUTOTUNING"] = "other"
    else:
        binding["gpu_device_path"] = "/TEST_ONLY_FAKE/other-device"
    report["request_sha256"] = sha256_bytes(canonical_json_bytes(request))
    # When: the real cohort assessor receives both completed executions.
    result = assess_fingerprints(
        [first, execution_fingerprint(binding, request, report, count, _observed(1))]
    )
    # Then: neither a match nor nondeterminism is invented across different computations.
    assert result["status"] == "not_assessed" and result["fix_required"] is False


@pytest.mark.parametrize(
    "difference",
    ["digest", "missing", "additional", "role"],
    ids=["bytes", "missing-output", "additional-output", "different-role"],
)
def test_should_require_a_fix_when_an_independent_same_work_output_digest_differs(
    difference: str,
) -> None:
    # Given: identical inputs and two real-shaped execution identities, but different final bytes.
    first = _fingerprint(0)
    binding, request, report = _execution(1)
    outputs = require_array(report["outputs"], "outputs")
    if difference == "digest":
        require_object(outputs[1], "output")["sha256"] = "8" * 64
    elif difference == "missing":
        outputs.pop()
    elif difference == "additional":
        outputs.append(_reference("next_ledger", "8"))
    else:
        require_object(outputs[1], "output")["name"] = "other_state"
    # When: the same-cohort output fingerprints are compared without a tolerance.
    result = assess_fingerprints(
        [first, execution_fingerprint(binding, request, report, 2, _observed(1))]
    )
    # Then: an observed mismatch is fix-required, not a fabricated cost/unsupported exception.
    assert result["status"] == "mismatched" and result["fix_required"] is True
    assert result["required_target"] == "repeatable"
    assert require_object(result["cost_exception"], "cost")["reason"] == (
        "qualified_paired_repeatability_cost_evidence_not_bound"
    )


@pytest.mark.parametrize(
    ("difference", "differing"),
    [
        pytest.param("digest", ["next_optimizer_state"], id="bytes"),
        pytest.param("missing", ["next_parameters"], id="missing-output"),
    ],
)
def test_should_name_differing_roles_without_a_size_when_only_output_digests_differ(
    difference: str, differing: list[str]
) -> None:
    # Given: two same-work executions whose bound output references differ in one role.
    first = _fingerprint(0)
    binding, request, report = _execution(1)
    outputs = require_array(report["outputs"], "outputs")
    if difference == "digest":
        require_object(outputs[1], "output")["sha256"] = "8" * 64
    else:
        outputs.pop(0)
    # When: the cohort is assessed from the digests the fingerprints carry.
    result = assess_fingerprints(
        [first, execution_fingerprint(binding, request, report, 2, _observed(1))]
    )
    # Then: the differing role is named and no count or magnitude of value differences is made up.
    cohort = require_object(require_array(result["cohorts"], "cohorts")[0], "cohort")
    assert cohort["status"] == "mismatched"
    assert cohort["differing_outputs"] == differing
    assert cohort["value_difference"] == {
        "status": "not_measured",
        "basis": "output_file_sha256_digests_only",
        "reason": "output_values_not_reread_by_the_repeatability_assessment",
    }


def test_should_add_no_difference_record_when_bound_outputs_match() -> None:
    # Given: two same-work executions with identical bound outputs.
    fingerprints = [_fingerprint(0), _fingerprint(1)]
    # When: the cohort is assessed.
    result = assess_fingerprints(fingerprints)
    # Then: a match carries no difference fields at all.
    cohort = require_object(require_array(result["cohorts"], "cohorts")[0], "cohort")
    assert cohort["status"] == "matched"
    assert "differing_outputs" not in cohort and "value_difference" not in cohort


def test_should_reject_a_duplicate_when_one_execution_is_presented_as_its_own_repeat() -> None:
    # Given: one authenticated execution, even if its fingerprint is copied independently.
    fingerprint = _fingerprint(0)
    # When: that same execution ID appears twice.
    # Then: the copied observation is not counted as two independent executions.
    with pytest.raises(BenchmarkError, match="execution reused"):
        assess_fingerprints([fingerprint, copy.deepcopy(fingerprint)])


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("request", id="foreign-request-binding"),
        pytest.param("execution", id="foreign-execution-id"),
        pytest.param("route", id="resolved-route-substitution"),
        pytest.param("failed", id="failed-execution"),
        pytest.param("role", id="duplicate-output-role"),
    ),
)
def test_should_refuse_a_foreign_completion_when_its_fingerprint_is_captured(defect: str) -> None:
    # Given: a completion with one adjacent corruption, not a trusted output claim.
    binding, request, report = _execution(0)
    if defect == "request":
        report["request_sha256"] = "0" * 64
    elif defect == "execution":
        report["request_id"] = "other"
    elif defect == "route":
        require_object(report["resolved_execution"], "execution")["compute_dtype"] = "fp32"
    elif defect == "failed":
        report["exit_code"] = 3
    else:
        outputs = require_array(report["outputs"], "outputs")
        outputs.append(copy.deepcopy(outputs[0]))
    # When: capture attempts to derive semantic identities from that completion.
    # Then: it fails closed before admitting repeatability evidence.
    with pytest.raises(BenchmarkError):
        execution_fingerprint(binding, request, report, 2, _observed(0))


def test_should_leave_missing_evidence_unassessed_when_a_sample_lacks_bound_fingerprints() -> None:
    # Given: a single sample without executed output identities.
    # When: assessment has no pair of comparable bound executions.
    result = assess_samples([{}])
    # Then: no match, unsupported state, or cost exception can be manufactured.
    assert result["status"] == "not_assessed"
    assert result["required_target"] == "repeatable" and result["fix_required"] is False


@pytest.mark.parametrize(
    "defect",
    ["overlap", "copied-boundary", "session"],
    ids=["overlapping-exchanges", "copied-exchange", "reused-session"],
)
def test_should_reject_reused_invocation_evidence_when_request_ids_are_distinct(
    defect: str,
) -> None:
    # Given: two IDs do not by themselves establish two independent completed invocations.
    first, second = _fingerprint(0), _fingerprint(1)
    left = require_object(first["invocation"], "first exchange")
    right = require_object(second["invocation"], "second exchange")
    if defect == "overlap":
        right["started_monotonic_ns"] = 50
    elif defect == "copied-boundary":
        second["invocation"] = copy.deepcopy(left)
    else:
        left["session_id"] = right["session_id"] = "same-actual-session"
    # When: observed invocation intervals or the ordinary session binding are reused.
    # Then: equality cannot be presented as independently observed repeatability.
    with pytest.raises(BenchmarkError, match=r"overlap|session reused"):
        assess_fingerprints([first, second])


@pytest.mark.parametrize(
    "evidence",
    ["matched", "singleton", "mismatched", "absent"],
    ids=["matched-can-rank", "one-cannot-rank", "mismatch-cannot-rank", "absent-cannot-rank"],
)
def test_should_keep_cost_unassessed_when_even_precise_tuning_speed_cannot_prove_exception(
    evidence: str,
) -> None:
    # Given: a precise synthetic 50% tuning gain, not a paired cost-of-repeatability comparison.
    first, second = _fingerprint(0), _fingerprint(1)
    if evidence == "mismatched":
        require_object(require_array(second["outputs"], "outputs")[0], "output")["sha256"] = (
            "0" * 64
        )
    assessment = assess_fingerprints([first] if evidence == "singleton" else [first, second])
    result: JsonObject = {
        "direction": "faster",
        "within_three_percent_margin": True,
        "paired_95_interval": {"lower": "0.49", "upper": "0.51"},
        "repeatability": {}
        if evidence == "absent"
        else {"baseline": assessment, "change": assessment},
    }
    # When: final tuning eligibility consumes the actual repeat assessment separately from timing.
    observed = gate_tuning_result(result)
    # Then: absent/mismatching evidence cannot rank or grant an exception through this interval.
    assert observed["direction"] == ("faster" if evidence == "matched" else "inconclusive")
    assert observed["repeatability_fix_required"] is (evidence == "mismatched")
    assert require_object(assessment["cost_exception"], "cost")["status"] == "not_assessed"
