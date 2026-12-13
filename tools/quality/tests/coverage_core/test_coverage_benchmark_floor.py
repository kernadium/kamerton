"""Explicit draft-row controls for dormant benchmark component coverage support."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import (
    coverage_artifacts,
    coverage_benchmark_floor,
    coverage_gate,
    coverage_mutations,
)
from kamerton_quality.coverage_core.coverage_floor_report import stating
from kamerton_quality.coverage_core.coverage_gate import (
    CensusFile,
    CoverageError,
    PythonRawReports,
    evaluate_raw_report,
    load_coverage_decision,
    write_canonical_json,
)
from kamerton_quality.coverage_core.coverage_source import CoverageSourceError
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.gate_registry import load_json_object

_ROOT = Path(__file__).resolve().parents[4]
_FIXTURE = Path(__file__).parents[1] / "fixtures/coverage-benchmark-subfloor.draft.json"
_BENCHMARK = coverage_benchmark_floor.SOURCE_ROOT + "/source.py"


def _decision(minimum: int = 8000) -> dict[str, object]:
    decision = copy.deepcopy(dict(load_json_object(_FIXTURE)))
    row = cast(
        list[dict[str, object]],
        cast(dict[str, object], decision["thresholds"])["protected_source_subfloors"],
    )[0]
    row["minimum_basis_points"] = minimum
    row["pass_rule"] = (
        f"10000 * benchmark_harness_covered_units >= {minimum} * benchmark_harness_total_units"
    )
    return decision


def _report(files: Mapping[str, tuple[int, int]]) -> dict[str, object]:
    return {
        "meta": {"branch_coverage": True, "version": "7.18.0"},
        "files": {
            path: {
                "excluded_lines": [],
                "summary": {
                    "covered_lines": covered,
                    "num_statements": total,
                    "covered_branches": 0,
                    "num_branches": 0,
                    "excluded_lines": 0,
                },
            }
            for path, (covered, total) in files.items()
        },
    }


def _evaluate(
    tmp_path: Path,
    decision: Mapping[str, object] | None,
    covered: int,
    total: int,
    lines: list[str],
) -> Mapping[str, object]:
    counts = {_BENCHMARK: (covered, total), "shared/source.py": (100000, 100000)}
    census = []
    for relative in counts:
        source = tmp_path / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("value_name = 1\n", encoding="utf-8")
        census.append(CensusFile(relative, 15, "0" * 64, "shared"))
    merged = _report(counts)
    suite = _report({_BENCHMARK: (0, total), "shared/source.py": (100000, 100000)})
    with stating(lines.append):
        return evaluate_raw_report(
            tmp_path,
            PythonRawReports(merged, suite, "python-canonical-suite-coverage.json", decision),
            census,
            (),
        )


@pytest.mark.parametrize(
    "minimum",
    [
        pytest.param(8000, id="reviewed-proposal"),
        pytest.param(8123, id="different-explicit-fixture"),
    ],
)
def test_should_count_merged_component_when_declared_floor_is_met(
    tmp_path: Path, minimum: int
) -> None:
    # Given: the draft row with at-floor merged counts and zero canonical-owned hits.
    decision = _decision(minimum)
    lines: list[str] = []
    # When: the existing evaluator counts the shared benchmark component.
    result = _evaluate(tmp_path, decision, minimum, 10000, lines)
    # Then: merged counts and the decision value govern; no newly selected value is hard-coded.
    assert result["status"] == "passed"
    row = cast(list[dict[str, object]], result["protected_source_subfloors"])[0]
    assert row["component_id"] == "benchmark_harness"
    assert row["judged_report"] == "python-coverage.json"
    assert cast(dict[str, int], row["counts"])["covered_units"] == minimum
    assert lines[-1].endswith(f"basis_points={minimum} minimum={minimum} passed")


@pytest.mark.parametrize(
    "covered,total",
    [pytest.param(7999, 10000, id="one-basis-point-below"), pytest.param(0, 0, id="empty")],
)
def test_should_refuse_component_when_shared_aggregate_cannot_mask_failure(
    tmp_path: Path, covered: int, total: int
) -> None:
    # Given: abundant covered shared source beside below-floor or empty component counts.
    lines: list[str] = []
    # When: the component declared in the explicit draft fixture is judged.
    with pytest.raises(CoverageError) as caught:
        _evaluate(tmp_path, _decision(), covered, total, lines)
    # Then: the component guard reports its failure without an aggregate overall verdict.
    assert caught.value.rule_id == "COV001_BENCHMARK_HARNESS_BELOW"
    assert all("aggregate" not in line for line in lines)
    assert lines[-1].endswith("failed" if total else "failed (empty)")


def test_should_leave_benchmark_floor_inactive_when_declaration_is_absent(tmp_path: Path) -> None:
    # Given: the existing authored decision fixture has no component-floor declaration.
    decision = _decision()
    thresholds = cast(dict[str, object], decision["thresholds"])
    thresholds["protected_source_subfloors"] = []
    assert all(
        row["component_id"] != "benchmark_harness"
        for row in cast(list[dict[str, object]], thresholds["protected_source_subfloors"])
    )
    lines: list[str] = []
    # When: existing shared-source counts are evaluated under that recipe.
    result = _evaluate(tmp_path, decision, 0, 10000, lines)
    # Then: no component policy is activated or inferred from source presence.
    assert result["status"] == "passed"
    assert result["protected_source_subfloors"] == []
    assert lines == []


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("minimum_basis_points", True, id="boolean-minimum"),
        pytest.param("minimum_basis_points", 0, id="zero-minimum"),
        pytest.param("minimum_basis_points", 10001, id="out-of-range-minimum"),
        pytest.param("source_root", "../escape", id="wrong-source"),
        pytest.param("requires_total_units_greater_than_zero", False, id="empty-waiver"),
        pytest.param("execution_scope", {}, id="missing-merged-judgment"),
        pytest.param("pass_rule", "covered >= total", id="altered-arithmetic"),
    ],
)
def test_should_refuse_draft_row_when_required_policy_field_is_invalid(
    field: str, value: object
) -> None:
    # Given: an explicit draft row with one required policy value changed.
    decision = _decision()
    row = cast(
        list[dict[str, object]],
        cast(dict[str, object], decision["thresholds"])["protected_source_subfloors"],
    )[0]
    row[field] = value
    # When: the dormant component reader parses the row.
    with pytest.raises(CoverageSourceError) as caught:
        coverage_benchmark_floor.read_floor(decision)
    # Then: malformed component policy never supplies a silent default.
    assert caught.value.rule_id == "COV001_INVALID_INPUT"


def test_should_fire_retained_guard_when_draft_fixture_is_one_unit_below(tmp_path: Path) -> None:
    # Given: a fixture repository explicitly carries the uninstalled reviewed row.
    write_canonical_json(tmp_path / "spec/decisions/COV-001.json", _decision(8123))
    fixture = tmp_path / "mutated"
    fixture.mkdir()
    # When: the existing mutation dispatcher executes the component's retained guard.
    observed = coverage_mutations.execute_mutation(
        tmp_path, "COV001_BENCHMARK_HARNESS_BELOW", fixture
    )
    # Then: the actual decision-derived rejection fires, not a newly hard-coded floor.
    assert observed == "COV001_BENCHMARK_HARNESS_BELOW"


def test_should_expose_missing_rejection_when_component_guard_is_mutated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the explicit draft mutation fixture and a deliberately missing component guard.
    write_canonical_json(tmp_path / "spec/decisions/COV-001.json", _decision())
    fixture = tmp_path / "mutated"
    fixture.mkdir()
    original = coverage_gate.passes_threshold
    monkeypatch.setattr(
        coverage_gate,
        "passes_threshold",
        lambda counts, minimum, empty_rule="COV001_EMPTY_DENOMINATOR": (
            True
            if empty_rule == coverage_benchmark_floor.BELOW_RULE
            else original(counts, minimum, empty_rule)
        ),
    )
    # When: the existing mutation dispatcher exercises the one-below fixture.
    observed = coverage_mutations.execute_mutation(
        tmp_path, "COV001_BENCHMARK_HARNESS_BELOW", fixture
    )
    # Then: the mutation observation refuses to claim the missing rejection fired.
    assert observed == "NOT_REJECTED"


def test_should_accept_current_recipe_when_component_floor_is_selected() -> None:
    # Given: the installed coverage decision and config retain approved identities.
    paths = coverage_execution.default_coverage_paths(_ROOT)
    # When: the existing current recipe authentication runs without any fixture override.
    decision = load_coverage_decision(paths)
    # Then: the explicit protected row activates the benchmark component, not source presence.
    floor = coverage_benchmark_floor.read_floor(decision)
    assert floor is not None
    assert (floor.source_root, floor.minimum_basis_points, floor.judged_report) == (
        coverage_benchmark_floor.SOURCE_ROOT,
        8000,
        "python-coverage.json",
    )


def test_should_accept_declared_boundary_when_existing_clean_fixture_executes(
    tmp_path: Path,
) -> None:
    # Given: the explicit fixture decision supplies its own selected threshold value.
    minimum_basis_points = 8123
    write_canonical_json(tmp_path / "spec/decisions/COV-001.json", _decision(minimum_basis_points))
    # When: the same existing clean fixture used by the control runner is evaluated at the floor.
    result = coverage_mutations._benchmark_fixture(tmp_path, tmp_path / "clean", 0)
    # Then: the component is nonempty and passes at that declared boundary.
    rows = cast(list[dict[str, object]], result["protected_source_subfloors"])
    assert result["status"] == "passed"
    assert rows[0]["component_id"] == "benchmark_harness"
    assert cast(dict[str, int], rows[0]["counts"])["covered_units"] == minimum_basis_points


def test_should_reject_duplicate_row_when_component_declaration_is_repeated() -> None:
    # Given: a draft fixture has two identical benchmark component declarations.
    decision = _decision()
    rows = cast(
        list[dict[str, object]],
        cast(dict[str, object], decision["thresholds"])["protected_source_subfloors"],
    )
    rows.append(copy.deepcopy(rows[0]))
    # When: the component policy reader resolves its declaration.
    with pytest.raises(CoverageSourceError) as caught:
        coverage_benchmark_floor.read_floor(decision)
    # Then: ambiguity never silently selects a first matching row.
    assert caught.value.rule_id == "COV001_INVALID_INPUT"


def test_should_reject_unapproved_recipe_when_draft_row_is_written_only_in_fixture(
    tmp_path: Path,
) -> None:
    # Given: operative configuration and an unapproved draft decision in an isolated fixture.
    paths = coverage_execution.default_coverage_paths(tmp_path)
    write_canonical_json(paths.decision_path, _decision())
    paths.configuration_path.parent.mkdir(parents=True, exist_ok=True)
    paths.configuration_path.write_bytes((_ROOT / "spec/coverage/python.coveragerc").read_bytes())
    # When: the existing authenticated current decision loader is invoked.
    with pytest.raises(CoverageError) as caught:
        load_coverage_decision(paths)
    # Then: implementing a reader never authorizes its draft recipe.
    assert caught.value.rule_id == "COV001_TAMPERED_DECISION"
    assert "COV-001" in str(caught.value)


def test_should_reuse_closed_child_when_declared_harness_command_is_prepared() -> None:
    # Given: the reviewed new command uses existing append collection and no new environment ID.
    command = {
        "id": "python_harness_coverage_run",
        "argv": [
            ".venv/bin/python",
            "-m",
            "coverage",
            "run",
            "--append",
            "--rcfile=spec/coverage/python.coveragerc",
            "-m",
            "pytest",
            "tools/test-harness/tests",
        ],
        "expected_exit": 0,
    }
    execution = {"commands": [command], "environment": {"default_environment_id": "closed_child"}}
    # When: existing command selection and runner environment validation prepare it.
    selected = coverage_artifacts.active_commands(execution, ())
    coverage_execution.require_runner_environments(execution, selected, closed=True)
    # Then: exactly the declared command survives, without a second runner or environment.
    assert selected == (command,)


def test_should_preserve_component_identity_when_existing_quality_command_widens() -> None:
    # Given: the ordinary command follower still uses the existing smoke_harness component.
    registry = load_json_object(_ROOT / "spec/quality-gates.json")
    components = cast(list[dict[str, object]], registry["components"])
    component = next(row for row in components if row["component_id"] == "smoke_harness")
    # When: its existing test command and registration are inspected.
    commands = cast(dict[str, list[list[str]]], component["gates"])["test"]
    # Then: the full test root is included, the bootstrap selftest stays, and no component is added.
    assert len([row for row in components if row["path"] == "tools/test-harness"]) == 1
    assert commands[1][-1] == "tools/test-harness/tests"
    assert commands[0][-2:] == ["--fixture-root", "tests/conformance/bootstrap/fixtures"]
