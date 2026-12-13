"""Native hardware diagnostic coverage scopes and dependency ordering."""

import json
from pathlib import Path

import pytest
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_environment, coverage_cpp_input
from kamerton_quality.coverage_execution.coverage_execution_dependencies import command_dependencies
from kamerton_quality.resource_classification import coverage_resources, gate_resources
from kamerton_quality.source_ownership.source_ownership_roots import (
    HARDWARE_LIMITS_COMPONENT_ID,
    hardware_limits_designation,
)

_REPOSITORY = Path(__file__).resolve().parents[4]


def test_should_bind_diagnostic_scopes_when_the_selected_cov_profile_is_authenticated() -> None:
    # Given: the existing two-engine COV profile extended with the exact ordinary designation.
    decision = json.loads((_REPOSITORY / "spec/decisions/COV-001.json").read_bytes())
    cpp = decision["denominator"]["cpp"]
    cpp["diagnostic_tools"] = [hardware_limits_designation()]
    # When: the existing root guard authenticates this selected diagnostic profile.
    coverage_cpp_environment.require_cov_roots(decision, diagnostics_active=True)
    # Then: deleting even the exact test-file designation is a missing-source refusal.
    cpp["diagnostic_tools"][0]["exact_test_files"] = []
    with pytest.raises(coverage_cpp.CppMissingSourceReportError, match="diagnostic scopes differ"):
        coverage_cpp_environment.require_cov_roots(decision, diagnostics_active=True)


def test_should_keep_host_collections_before_merge_when_the_diagnostic_component_is_selected() -> (
    None
):
    # Given: isolated literal command rows using the existing closed C++ child.
    command_ids = (
        *coverage_cpp_input.CPP_FAMILY_COMMAND_IDS[:-2],
        *coverage_cpp_input.CPP_DIAGNOSTIC_COMMAND_IDS,
        *coverage_cpp_input.CPP_FAMILY_COMMAND_IDS[-2:],
    )
    rows = [
        {
            "activation_quality_component_id": (
                HARDWARE_LIMITS_COMPONENT_ID
                if command.startswith("hardware_limits_")
                else "cpp_kokkos"
                if command.startswith("cpp_kokkos_")
                else "cpp_hip"
            ),
            "argv": ["fixture-command"],
            "environment_id": "cpp_coverage_child",
            "expected_exit": 0,
            "id": command,
            "phase": "before_verify",
            **(
                {"stdout_path": coverage_cpp.CPP_RAW_PATH} if command == "cpp_llvm_cov_json" else {}
            ),
        }
        for command in command_ids
    ]
    execution: dict[str, object] = {"shell": False, "admitted_language_commands": rows}
    # When: the exact selected collection is prepared and one native row is then removed.
    selected = coverage_cpp_input.admitted_commands(execution, diagnostics_active=True)
    dependencies = command_dependencies(selected, dotnet_active=False)
    rows.pop(6)
    # Then: no partial native collection or hidden parallel GPU consumer can pass.
    assert [row["id"] for row in selected] == list(command_ids)
    assert dependencies["hardware_limits_cpu_coverage_configure"] == frozenset(
        {"cpp_coverage_test", "cpp_kokkos_coverage_test"}
    )
    assert dependencies["hardware_limits_rocm_coverage_configure"] == frozenset(
        {"hardware_limits_cpu_coverage_test"}
    )
    assert dependencies["cpp_coverage_merge"] == frozenset(
        {"cpp_coverage_test", "cpp_kokkos_coverage_test", "hardware_limits_rocm_coverage_test"}
    )
    assert all(
        "gpu" in coverage_resources(row)
        for row in selected
        if str(row["id"]).startswith("hardware_limits_")
    )
    assert gate_resources(HARDWARE_LIMITS_COMPONENT_ID, "build", ("cmake",)) == frozenset({"gpu"})
    with pytest.raises(ValueError, match="collection commands are absent"):
        coverage_cpp_input.admitted_commands(execution, diagnostics_active=True)
