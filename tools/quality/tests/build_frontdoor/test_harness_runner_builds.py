"""A check or test that runs the harness tests builds the .NET runners they start first."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_build import execution
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets


def _component(identifier: str, **gates: tuple[tuple[str, ...], ...]) -> QualityComponent:
    return QualityComponent(
        identifier, "interpreted", Path(identifier), gates, SourceBudgets(450, 80, 300, 10)
    )


_HARNESS = _component("smoke_harness", test=(("harness-test",),))
_EDUCATIONAL = _component(
    "dotnet_educational", build=(("build-educational",),), test=(("test-educational",),)
)
_OPTIMIZED = _component(
    "dotnet_optimized", build=(("build-optimized",),), test=(("test-optimized",),)
)
_ALL = (_HARNESS, _EDUCATIONAL, _OPTIMIZED)


def _gates(selected: list[QualityComponent]) -> dict[str, list[str]]:
    return {component.component_id: sorted(component.gates) for component in selected}


@pytest.mark.parametrize("verb", ["check", "test"], ids=["check", "test"])
def test_should_add_the_dotnet_builds_when_the_harness_tests_are_selected_alone(verb: str) -> None:
    # Given: a check or test that selected only the harness component.
    # When: the selection is completed with what the harness tests read.
    selected = execution._with_runner_builds(_ALL, [_HARNESS], verb)
    # Then: both .NET builds run with it, and only their build gates.
    assert _gates(selected) == {
        "smoke_harness": ["test"],
        "dotnet_educational": ["build"],
        "dotnet_optimized": ["build"],
    }


def test_should_keep_the_gates_of_a_selected_dotnet_component_when_its_build_is_added() -> None:
    # Given: the harness and one .NET component selected for its tests only.
    only_tests = QualityComponent(
        _EDUCATIONAL.component_id,
        _EDUCATIONAL.kind,
        _EDUCATIONAL.path,
        {"test": _EDUCATIONAL.gates["test"]},
        _EDUCATIONAL.source_budgets,
    )
    # When: the selection is completed.
    selected = execution._with_runner_builds(_ALL, [_HARNESS, only_tests], "test")
    # Then: that component runs its build and then its tests; the other gets its build only.
    assert _gates(selected) == {
        "smoke_harness": ["test"],
        "dotnet_educational": ["build", "test"],
        "dotnet_optimized": ["build"],
    }


@pytest.mark.parametrize(
    ("selection", "verb"),
    [
        pytest.param([_HARNESS], "build", id="build-verb"),
        pytest.param([_EDUCATIONAL], "check", id="no-harness"),
    ],
)
def test_should_add_nothing_when_nothing_selected_reads_the_runners(
    selection: list[QualityComponent], verb: str
) -> None:
    # Given: a build, or a selection without the harness tests.
    # When: the selection is completed.
    selected = execution._with_runner_builds(_ALL, selection, verb)
    # Then: it is unchanged.
    assert selected == selection
