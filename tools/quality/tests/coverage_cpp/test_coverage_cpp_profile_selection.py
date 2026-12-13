"""Current C++ engine/native diagnostic profile selection follows its actual registrations."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from kamerton_quality.coverage_cpp import coverage_cpp_input
from kamerton_quality.gate_registry import load_engine_ids, load_json_object
from kamerton_quality.source_ownership.source_ownership_roots import hardware_limits_selected

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def test_should_prepare_the_decision_commands_when_the_decision_declares_the_cpp_row() -> None:
    # Given: the approved COV-001 decision in this repository.
    decision = load_json_object(_REPOSITORY_ROOT / "spec/decisions/COV-001.json")
    execution: Any = copy.deepcopy(decision["execution"])
    declared = [
        row
        for row in execution.get("admitted_language_commands", [])
        if row.get("activation_quality_component_id") == "cpp_hip"
    ]
    # When: actual engine and diagnostic registrations select the atomic two-engine C++ profile.
    engine_ids = load_engine_ids(_REPOSITORY_ROOT / "spec/engines.json")
    assert "cpp_hip" in engine_ids and "cpp_kokkos" in engine_ids
    diagnostics_active = hardware_limits_selected(_REPOSITORY_ROOT)
    selected = (
        coverage_cpp_input.admitted_commands(execution, diagnostics_active=diagnostics_active)
        if declared
        else ()
    )
    # Then: the active registry selects every stamped command in exact 8- or 14-row order.
    expected: tuple[str, ...] = coverage_cpp_input.CPP_FAMILY_COMMAND_IDS
    if diagnostics_active:
        expected = (*expected[:-2], *coverage_cpp_input.CPP_DIAGNOSTIC_COMMAND_IDS, *expected[-2:])
    assert tuple(row["id"] for row in selected) == (expected if declared else ())
