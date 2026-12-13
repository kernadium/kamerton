"""The C++ negative controls (``cpp_required_ids``), the clean control and the C++ floor proof."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.checker_controls import checker_registry
from kamerton_quality.coverage_core import coverage_mutations
from kamerton_quality.coverage_core.coverage_source import CoverageContribution, CoverageCounts
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_mutations, coverage_cpp_runtime
from kamerton_quality.gate_registry import RegistryError, load_json_object

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def test_should_fire_every_cpp_specific_rule_when_its_adjacent_fixture_runs(
    tmp_path: Path,
) -> None:
    # Given: every C++-specific mutation, each with its own isolated fixture root
    mutation_ids = sorted(coverage_cpp_mutations.MUTATION_IDS)
    observed: dict[str, str] = {}
    # When: each mutation crosses the production seam it guards
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = coverage_cpp_mutations.execute(
            _REPOSITORY_ROOT, mutation_id, fixture
        )
    # Then: every mutation reports its own refusal identifier
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}


def test_should_fire_every_generic_rule_when_its_cpp_realization_runs(tmp_path: Path) -> None:
    # Given: every language-neutral control that also has a concrete C++ realization
    mutation_ids = sorted(coverage_cpp_mutations.GENERIC_MUTATION_IDS)
    observed: dict[str, str] = {}
    # When: each C++ realization executes in isolation
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = coverage_cpp_mutations.execute_generic(
            _REPOSITORY_ROOT, mutation_id, fixture
        )
    # Then: each fires through the C++ adapter rather than by inheritance
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}


@pytest.mark.parametrize(
    ("revert", "expected"),
    (
        pytest.param(False, "COV001_ENGINE_MASKED", id="cpp-floor-judged"),
        pytest.param(True, "NOT_REJECTED", id="cpp-floor-reverted"),
    ),
)
def test_should_fire_the_engine_floor_mutation_only_when_cpp_units_reach_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revert: bool, expected: str
) -> None:
    # Given: the registered floor mutation, whose C++ half misses 8,000 while the aggregate passes
    original = coverage_cpp.project_cpp_coverage

    def projection(
        report: coverage_cpp.CppCoverageReport,
        engine_ids: Sequence[str],
        *,
        include_in_aggregate: bool,
    ) -> CoverageContribution:
        contribution = original(report, engine_ids, include_in_aggregate=include_in_aggregate)
        if not revert:
            return contribution
        zero = dict.fromkeys(engine_ids, CoverageCounts(0, 0, 0, 0))
        return dataclasses.replace(contribution, engine_counts=zero)

    monkeypatch.setattr(coverage_cpp, "project_cpp_coverage", projection)
    # When: the conjunctive mutation runs its Python, Rust and C++ realizations
    observed = coverage_mutations.execute_mutation(
        _REPOSITORY_ROOT, "COV001_ENGINE_MASKED", tmp_path
    )
    # Then: it fires only while the C++ engine floor is judged; reverted, it is not rejected
    assert observed == expected


def test_should_withhold_generic_credit_when_the_cpp_realization_does_not_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a generic control whose C++ realization is made ineffective
    monkeypatch.setattr(
        coverage_cpp_mutations, "execute_generic", lambda *_arguments: "NOT_REJECTED"
    )
    # When: the registered conjunctive mutation is evaluated
    observed = coverage_mutations.execute_mutation(_REPOSITORY_ROOT, "COV001_ROUNDING", tmp_path)
    # Then: the Python and Rust realizations alone cannot claim it
    assert observed == "NOT_REJECTED"


def test_should_not_reject_the_branch_probe_when_its_measured_miss_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a probe report whose counts no longer carry the measured branch miss
    covered = coverage_cpp.CppCoverageReport((), CoverageCounts(12, 12, 4, 4))
    monkeypatch.setattr(coverage_cpp_runtime, "run_probe", lambda *_arguments: covered)
    # When: the branch-miss mutation runs
    observed = coverage_cpp_runtime.execute_branch_miss(_REPOSITORY_ROOT, tmp_path)
    # Then: a probe that misses nothing cannot fire the branch-miss rule
    assert observed == "NOT_REJECTED"


def test_should_pass_the_clean_control_when_the_closed_child_builds_the_probe() -> None:
    # Given: the pinned ROCm toolchain and the attested cmake, ctest, ld and ninja
    # When: the positive control runs the probe through the exact empty-base child
    coverage_cpp_mutations.run_clean_control(_REPOSITORY_ROOT)
    # Then: it completes, and the registry records it with the COV001 control
    assert checker_registry._CHECKER_CONTROLS["coverage_gate"] == "COV001_CONTROL"


def test_should_register_exactly_the_cpp_ids_when_the_checker_registry_is_loaded() -> None:
    # Given: the committed checker registry and the decision in this repository
    registry = checker_registry.load_checker_registry(
        _REPOSITORY_ROOT / "spec/checker-registry.json"
    )
    decision = load_json_object(_REPOSITORY_ROOT / "spec/decisions/COV-001.json")
    # When: the C++ identifiers are read from the registry and the decision is authenticated
    registered = frozenset(
        item for item in registry["coverage_gate"] if item.startswith("COV001_CPP_")
    )
    coverage_cpp_mutations.require_decision_denominator(decision)
    # Then: the registry binds exactly the nine C++ mutation identifiers
    assert registered == coverage_cpp_mutations.MUTATION_IDS


@pytest.mark.parametrize(
    ("controls", "denominator"),
    (
        pytest.param({"cpp_clean_environment_control": "fixture"}, {"cpp": {}}, id="ids-absent"),
        pytest.param(
            {
                "cpp_clean_environment_control": "fixture",
                "cpp_required_ids": ["COV001_CPP_STALE_RAW"],
            },
            {},
            id="ids-incomplete",
        ),
        pytest.param(
            {"cpp_required_ids": sorted(coverage_cpp_mutations.MUTATION_IDS)},
            {"cpp": {}},
            id="clean-control-absent",
        ),
    ),
)
def test_should_refuse_the_decision_when_its_cpp_control_denominator_differs(
    controls: Mapping[str, Any], denominator: Mapping[str, Any]
) -> None:
    # Given: a decision declaring the C++ row with an incomplete control denominator
    decision = {"denominator": denominator, "negative_controls": controls}
    # When: the implementation authenticates the decision's C++ controls
    with pytest.raises(RegistryError) as refusal:
        coverage_cpp_mutations.require_decision_denominator(decision)
    # Then: completeness cannot be claimed by registry evidence alone
    assert str(refusal.value) == "COV-001 C++ mutation denominator differs"
