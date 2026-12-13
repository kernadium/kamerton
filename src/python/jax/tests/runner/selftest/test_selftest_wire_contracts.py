"""Direct unit and refusal tests for shared selftest wire closure and verdict serialization."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
)
from kamerton_python_shared.selftest.closure import complete_selftest_rows
from kamerton_python_shared.selftest.verdict import tolerance_result_json

from kamerton_jax.runner.selftest.selftest_fixtures import load_build_selftest_fixtures
from runner.selftest.test_selftest_graph_source import _SOURCE_ROOT, _request


def _wire_rows(tmp_path: Path) -> tuple[list[dict[str, Any]], tuple[dict[str, Any], ...]]:
    fixtures = load_build_selftest_fixtures(_SOURCE_ROOT, _request(tmp_path).requested_execution)
    roster = fixtures.roster
    results = tuple(
        {
            "fixture_id": row["fixture_id"],
            "comparison_kind": row["comparison"]["kind"],
            "expected_identity": [],
            "observed_identity": [],
            "comparison_evidence": {},
            "verdict": "failed" if row["comparison"]["kind"] == "exact_bytes" else "no_evidence",
        }
        for row in roster
    )
    return roster, results


def _nominal_diagnostic() -> NumericComparisonDiagnostic:
    return NumericComparisonDiagnostic(
        comparison_id="loss",
        passed=True,
        reference_norm=1.0,
        error_norm=0.0,
        absolute_limit=0.125,
        relative_limit=None,
        effective_limit=0.125,
        maximum_absolute_error=0.0,
        maximum_finite_relative_error=0.0,
        first_violating_flat_index=None,
        bf16_mismatch_count=None,
        bf16_permitted_mismatch_count=None,
        maximum_nonexempt_bf16_code_distance=None,
        failure_reason_ids=(),
    )


def test_should_restore_roster_order_when_complete_wire_rows_are_closed(tmp_path: Path) -> None:
    # Given: six deliberately nonpassing wire rows supplied in reverse roster order.
    roster, rows = _wire_rows(tmp_path)
    # When: complete_selftest_rows closes and orders them against the declared roster.
    ordered = complete_selftest_rows(roster, tuple(reversed(rows)))
    # Then: exact roster order is restored and no_evidence never becomes pass.
    assert [row["fixture_id"] for row in ordered] == [row["fixture_id"] for row in roster]
    assert sum(row["verdict"] == "no_evidence" for row in ordered) == 2
    assert all(row["verdict"] not in ("pass", "passed") for row in ordered)


@pytest.mark.parametrize(
    ("fault", "expected_message"),
    (
        pytest.param("omitted", "complete declared denominator", id="omitted-row"),
        pytest.param("duplicate", "complete declared denominator", id="duplicate-row"),
        pytest.param("extra", "complete declared denominator", id="extra-row"),
        pytest.param("extra-field", "closed declared row", id="open-extra-field"),
        pytest.param("wrong-kind", "closed declared row", id="mismatched-comparison-kind"),
        pytest.param("unknown-verdict", "foreign verdict", id="unknown-verdict-value"),
    ),
)
def test_should_refuse_mutated_wire_rows_when_closure_contract_is_violated(
    tmp_path: Path, fault: str, expected_message: str
) -> None:
    # Given: a valid six-row wire payload with one concrete denominator or schema fault planted.
    roster, original = _wire_rows(tmp_path)
    mutated = list(original)
    if fault == "omitted":
        mutated.pop()
    elif fault == "duplicate":
        mutated[-1] = mutated[0]
    elif fault == "extra":
        mutated.append({**mutated[0], "fixture_id": "foreign_fixture_id"})
    elif fault == "extra-field":
        mutated[0] = {**mutated[0], "undeclared_field": "forged"}
    elif fault == "wrong-kind":
        wrong_kind = (
            "numerical" if mutated[0]["comparison_kind"] == "exact_bytes" else "exact_bytes"
        )
        mutated[0] = {**mutated[0], "comparison_kind": wrong_kind}
    else:
        mutated[0] = {**mutated[0], "verdict": "success"}
    # When: complete_selftest_rows validates the mutated rows against the valid roster.
    # Then: partial, open, mismatched, or foreign rows are refused loudly.
    with pytest.raises(ValueError, match=expected_message):
        complete_selftest_rows(roster, tuple(mutated))
    assert len(original) == len(roster) == 6


def test_should_serialize_canonical_wire_bytes_when_verdict_is_projected() -> None:
    # Given: one canonical passing verdict with null optional BF16 fields.
    diagnostic = _nominal_diagnostic()
    verdict = ToleranceComparisonVerdict(
        status="pass", comparisons=(diagnostic,), exact_failure_reason_ids=()
    )
    # When: tolerance_result_json encodes the closed wire document.
    encoded = tolerance_result_json(verdict)
    decoded = json.loads(encoded)
    # Then: RFC 8785 bytes and closed fields match the retained verdict without coercion.
    assert set(decoded) == {"status", "comparisons", "exact_failure_reason_ids"}
    assert decoded["status"] == "pass"
    assert decoded["exact_failure_reason_ids"] == []
    assert len(decoded["comparisons"]) == 1
    assert decoded["comparisons"][0]["comparison_id"] == "loss"
    assert decoded["comparisons"][0]["relative_limit"] is None
    assert rfc8785.dumps(decoded) == encoded
    assert not encoded.startswith(b"\n") and not encoded.endswith(b"\n")


def test_should_preserve_no_evidence_payload_when_canonical_evidence_is_absent() -> None:
    # Given: a canonical ComparisonNoEvidence record with ordered detail identifiers.
    verdict = ComparisonNoEvidence(
        status="no_evidence",
        reason_id="unresolved_elementary_route",
        detail_ids=("sqrt", "exp"),
    )
    # When: tolerance_result_json serializes the no-evidence variant.
    decoded = json.loads(tolerance_result_json(verdict))
    # Then: status, reason_id, and detail_ids stay exact and never coerce to pass.
    assert decoded == {
        "status": "no_evidence",
        "reason_id": "unresolved_elementary_route",
        "detail_ids": ["sqrt", "exp"],
    }


@pytest.mark.parametrize(
    ("fault", "expected_error", "expected_message"),
    (
        pytest.param("foreign-record", TypeError, "exact canonical judge result", id="foreign"),
        pytest.param("unknown-status", ValueError, "outside the wire enum", id="unknown-status"),
        pytest.param("integer-status", ValueError, "outside the wire enum", id="integer-status"),
        pytest.param("empty-comparisons", ValueError, "every declared comparison", id="empty"),
        pytest.param("duplicate-id", ValueError, "repeat an observable identity", id="duplicate"),
        pytest.param("contradictory-pass", ValueError, "contradicts its retained", id="contradict"),
        pytest.param("integer-float", ValueError, "floating member is invalid", id="int-float"),
        pytest.param("boolean-count", ValueError, "nonnegative integers or null", id="bool-count"),
        pytest.param("infinite-norm", ValueError, "floating member is invalid", id="inf-norm"),
        pytest.param("empty-reason", ValueError, "outside the wire variant", id="empty-reason"),
    ),
)
def test_should_refuse_malformed_verdict_when_wire_serializer_checks_fields(
    fault: str, expected_error: type[Exception], expected_message: str
) -> None:
    # Given: a valid canonical verdict with one planted type, enum, or invariant fault.
    diagnostic = _nominal_diagnostic()
    payload: Any = ToleranceComparisonVerdict(
        status="pass", comparisons=(diagnostic,), exact_failure_reason_ids=()
    )
    if fault == "foreign-record":
        payload = {"status": "pass"}
    elif fault == "unknown-status":
        payload = replace(payload, status="success")
    elif fault == "integer-status":
        payload = replace(payload, status=1)
    elif fault == "empty-comparisons":
        payload = replace(payload, comparisons=())
    elif fault == "duplicate-id":
        payload = replace(payload, comparisons=(diagnostic, diagnostic))
    elif fault == "contradictory-pass":
        payload = replace(payload, exact_failure_reason_ids=("exact_update_count",))
    elif fault == "empty-reason":
        payload = ComparisonNoEvidence(status="no_evidence", reason_id="", detail_ids=())
    else:
        field_mutations: dict[str, dict[str, Any]] = {
            "integer-float": {"reference_norm": 1},
            "boolean-count": {"bf16_mismatch_count": True},
            "infinite-norm": {"reference_norm": float("inf")},
        }
        payload = replace(payload, comparisons=(replace(diagnostic, **field_mutations[fault]),))
    # When: tolerance_result_json validates the mutated object.
    # Then: every malformed field or contradictory status is refused without coercion.
    with pytest.raises(expected_error, match=expected_message):
        tolerance_result_json(payload)
    assert diagnostic == _nominal_diagnostic()
