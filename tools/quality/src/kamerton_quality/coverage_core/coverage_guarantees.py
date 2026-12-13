"""Validate fixed coverage floor and denominator guarantees in COV-001."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import rfc8785

from ..registry_values import is_coverage_minimum

COVERAGE_FLOOR_CHANGED = "COV001_COVERAGE_FLOOR_CHANGED"
# Revision boundary for an explicitly required Python coverage core, not the active revision.
PYTHON_CORE_POLICY_REVISION = 41


class CoverageGuaranteeError(ValueError):
    """Raised when a fixed coverage floor or denominator guarantee in COV-001 has changed."""

    def __init__(self, rule_id: str, subject: str, message: str) -> None:
        super().__init__(f"{rule_id} {subject}: {message}")
        self.rule_id = rule_id
        self.subject = subject
        self.message = message


def _coverage_guarantee(actual: object, expected: object, guarantee: str) -> None:
    if rfc8785.dumps(cast(Any, actual)) != rfc8785.dumps(cast(Any, expected)):
        raise CoverageGuaranteeError(
            COVERAGE_FLOOR_CHANGED,
            "COV-001",
            f"{guarantee} changed from the fixed coverage contract",
        )


def _coverage_object(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise CoverageGuaranteeError(
            COVERAGE_FLOOR_CHANGED,
            "COV-001",
            "closed guarantee object differs from the fixed coverage contract",
        )
    return cast(Mapping[str, object], value)


def _coverage_floors(decision: Mapping[str, object]) -> None:
    thresholds = _coverage_object(decision.get("thresholds"))
    if "aggregate" in thresholds or "aggregate_release_scope" in thresholds:
        raise CoverageGuaranteeError(
            COVERAGE_FLOOR_CHANGED,
            "COV-001",
            "per-component-only coverage floor changed: aggregate minimum is disallowed",
        )
    _coverage_guarantee(
        thresholds.get("per_engine"),
        {
            "minimum_basis_points": 8000,
            "requires_total_units_greater_than_zero": True,
            "pass_rule": "10000 * engine_covered_units >= 8000 * engine_total_units",
        },
        "engine floor and nonempty PASS meaning",
    )
    for name in ("integer_arithmetic_only", "display_percentages_are_informational_only"):
        if thresholds.get(name) is not True:
            raise CoverageGuaranteeError(
                COVERAGE_FLOOR_CHANGED,
                "COV-001",
                "integer PASS arithmetic floor changed",
            )
    rows = thresholds.get("protected_source_subfloors")
    if not isinstance(rows, list):
        raise CoverageGuaranteeError(
            COVERAGE_FLOOR_CHANGED,
            "COV-001",
            "component floor list differs from the fixed coverage contract",
        )
    selected = [_coverage_object(row) for row in cast(list[object], rows)]
    identifiers = [row.get("component_id") for row in selected]
    if not all(isinstance(identifier, str) and identifier for identifier in identifiers) or len(
        identifiers
    ) != len(set(identifiers)):
        raise CoverageGuaranteeError(
            COVERAGE_FLOOR_CHANGED,
            "COV-001",
            "component floor list must define one fixed floor per component",
        )
    for component, minimum, counts in (
        ("benchmark_harness", 8000, "benchmark_harness"),
        ("canonical_reference", 9834, "canonical_suite"),
    ):
        matches = [row for row in selected if row["component_id"] == component]
        _coverage_guarantee(len(matches), 1, f"{component} floor presence")
        row = matches[0]
        _coverage_guarantee(
            {
                name: row.get(name)
                for name in (
                    "minimum_basis_points",
                    "requires_total_units_greater_than_zero",
                    "pass_rule",
                )
            },
            {
                "minimum_basis_points": minimum,
                "requires_total_units_greater_than_zero": True,
                "pass_rule": f"10000 * {counts}_covered_units >= {minimum} * {counts}_total_units",
            },
            f"{component} floor and nonempty PASS meaning",
        )
    for row in selected:
        shared_minimum = row.get("minimum_basis_points")
        if (
            not is_coverage_minimum(shared_minimum)
            or row.get("requires_total_units_greater_than_zero") is not True
        ):
            raise CoverageGuaranteeError(
                COVERAGE_FLOOR_CHANGED,
                "COV-001",
                "component floor minimum must remain a fixed nonzero basis-point bound",
            )


def verify_coverage_guarantees(decision: Mapping[str, object]) -> None:
    """Check fixed coverage floors, denominators, and Python core settings in COV-001."""
    _coverage_floors(decision)
    _verify_core_guarantees(decision)
    denominator = _coverage_object(decision.get("denominator"))
    for name in ("generated_source_exclusions", "vendor_source_exclusions"):
        _coverage_guarantee(denominator.get(name), [], "coverage exclusions")
    python = _coverage_object(denominator.get("python"))
    scaffolding = _coverage_object(python.get("type_scaffolding_exclusions"))
    _coverage_guarantee(
        scaffolding.get("patterns"),
        [r"^\s*@(typing\.)?overload$", r"^\s*\.\.\.\s*$"],
        "type-scaffolding exclusions",
    )
    _coverage_guarantee(
        denominator.get("per_file_units"),
        {
            "covered_branches": "summary.covered_branches",
            "covered_statements": "summary.covered_lines",
            "covered_units": "summary.covered_lines + summary.covered_branches",
            "total_branches": "summary.num_branches",
            "total_statements": "summary.num_statements",
            "total_units": "summary.num_statements + summary.num_branches",
        },
        "statement-plus-branch PASS denominator",
    )
    census = _coverage_object(denominator.get("file_census"))
    for name, value in (
        ("include_symlinks", False),
        ("missing_or_extra_report_file", "fail"),
        ("unclassified_python_source", "fail"),
    ):
        _coverage_guarantee(census.get(name), value, "complete authenticated source census")
    evidence = _coverage_object(decision.get("evidence"))
    identity = _coverage_object(evidence.get("coverage_input_sha256"))
    _coverage_guarantee(
        identity.get("algorithm"), "SHA-256 over RFC8785 canonical JSON", "evidence validity"
    )


def _verify_core_guarantees(decision: Mapping[str, object]) -> None:
    revision = decision.get("revision")
    execution = decision.get("execution")
    if (type(revision) is int and revision >= PYTHON_CORE_POLICY_REVISION) or (
        isinstance(execution, dict) and "python_coverage_core" in execution
    ):
        core = execution.get("python_coverage_core") if isinstance(execution, dict) else None
        values = core if isinstance(core, dict) else {}
        _coverage_guarantee(values.get("default_core"), "sys.monitoring", "actual Python core")
        if values.get("actual_core_required") is not True:
            raise CoverageGuaranteeError(
                COVERAGE_FLOOR_CHANGED,
                "COV-001",
                "actual Python coverage core requirement changed from the fixed contract",
            )
