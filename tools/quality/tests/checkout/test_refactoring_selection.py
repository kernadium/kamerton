"""Exact coverage ownership cannot hide ordinary tests sharing ambiguous words or filenames."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.language_verification import refactoring

_ROOT = Path(__file__).resolve().parents[4]
_ORDINARY_CASES = (
    (
        "tools/quality/tests/rust_inputs/test_recipe_anchors.py",
        "test_should_anchor_only_actual_recipe_metadata_when_test_inputs_are_not_yet_discovered",
    ),
    (
        "tools/quality/tests/rust_inputs/test_recipe_anchors.py",
        "test_should_preserve_configured_argv_equality_when_build_recipe_inputs_are_discovered",
    ),
    (
        "tools/quality/tests/duplication/test_duplication_gate.py",
        "test_should_reject_census_when_new_owned_source_root_is_uncovered",
    ),
    (
        "tools/test-harness/tests/tuning/test_tuning_statistics.py",
        "test_should_reserve_both_memory_collectors_when_scored_counts_are_frozen",
    ),
    (
        "tools/test-harness/tests/forward_session/test_sample_identity.py",
        "test_should_create_sample_when_production_collector_reaches_real_identity_owner",
    ),
    (
        "tools/test-harness/tests/smoke/test_smoke_coverage_edges.py",
        "test_should_accept_repository_root_when_working_directory_is_dot",
    ),
    (
        "tools/quality/tests/checker_controls/test_cli_coverage.py",
        "test_should_execute_accounting_routes_when_required_flags_are_present",
    ),
    (
        "tools/quality/tests/checker_controls/test_cli_coverage.py",
        "test_should_route_integrity_commands_when_receipts_are_requested",
    ),
    (
        "tools/test-harness/tests/core/test_benchmark_coverage_binding.py",
        "test_should_refuse_preparation_when_profile_changes_after_plan_binding",
    ),
    (
        "tools/test-harness/tests/core/test_benchmark_coverage_binding.py",
        "test_should_declare_exact_ordinary_selection_when_registered_commands_are_inspected",
    ),
)
_COVERED_CASES = (
    (
        "tools/quality/tests/checker_controls/test_cli_coverage.py",
        "test_should_write_census_when_coverage_inputs_are_bound",
    ),
    (
        "tools/test-harness/tests/core/test_benchmark_coverage_binding.py",
        "test_should_refuse_before_execution_when_coverage_binding_is_missing_or_stale",
    ),
)
_UNKNOWN_CASES = (
    (
        "tools/quality/tests/new_area/test_coverage_gate.py",
        "test_should_launch_no_child_when_coverage_preflight_fails",
    ),
    (
        "tools/test-harness/tests/test_new_collectors.py",
        "test_should_keep_unknown_covered_cases_when_ordinary_collection_runs",
    ),
)
_BUILTIN = "test_should_fire_every_builtin_rule_when_direct_controls_execute"


def test_should_refuse_missing_policy_when_native_fixture_has_not_installed_it(
    tmp_path: Path,
) -> None:
    # Given: A disposable repository has no committed development policy input.
    # When: The same production loader used by native routing reads it.
    with pytest.raises(RegistryError, match="regular committed input") as caught:
        refactoring.load(tmp_path)
    # Then: Fixture repair did not turn a missing registry into an implicit default.
    assert not (tmp_path / refactoring.POLICY_PATH).exists()
    assert "registry" in str(caught.value)


def test_should_keep_real_ordinary_cases_when_their_names_share_measurement_words() -> None:
    # Given: Real existing ordinary tests, including mixed modules with misleading filenames.
    # When: Exact path/case ownership is compared with those tests' actual declarations.
    declarations = {
        relative: {
            node.name
            for node in ast.walk(ast.parse((_ROOT / relative).read_text()))
            if isinstance(node, ast.FunctionDef)
        }
        for relative, _name in _ORDINARY_CASES
    }
    selected = tuple(
        (relative, name)
        for relative, name in _ORDINARY_CASES
        if not refactoring.suspended_tool_path(relative)
        and not refactoring.suspended_tool_test(relative, name)
    )
    # Then: Every real ordinary neighbor stays selected; the regression names are not invented.
    assert selected == _ORDINARY_CASES
    assert all(name in declarations[relative] for relative, name in _ORDINARY_CASES)


def test_should_keep_unknown_paths_and_cases_when_no_coverage_owner_was_reviewed() -> None:
    # Given: Names resembling known coverage modules/cases, but without that exact owner.
    unknown = "tools/quality/tests/new_area/test_coverage_gate.py"
    mixed = "tools/quality/tests/checker_controls/test_cli_coverage.py"
    # When: New ordinary controls and an unrelated COV-looking parameter are classified.
    observed = (
        refactoring.suspended_tool_path(unknown),
        refactoring.suspended_tool_test(unknown, "test_should_pass_when_collector_is_discovered"),
        refactoring.suspended_tool_test(mixed, "test_should_keep_new_ordinary_collector_control"),
        refactoring.suspended_tool_test(
            "tools/quality/tests/duplication/test_duplication_gate.py", "case[COV001_X]"
        ),
    )
    # Then: No global substring, basename or parameter inference drops unknown ordinary tests.
    assert observed == (False, False, False, False)


def _fixture_modules(root: Path) -> None:
    cases = (
        *_ORDINARY_CASES,
        *_UNKNOWN_CASES,
        *_COVERED_CASES,
        (
            "tools/quality/tests/coverage_core/test_coverage_gate.py",
            "test_should_fail_when_measured_floor_is_low",
        ),
    )
    grouped: dict[str, list[str]] = {}
    for relative, name in cases:
        grouped.setdefault(relative, []).append(
            f"def {name}():\n    raise AssertionError('collection only')\n"
        )
    grouped["tools/quality/tests/checker_controls/test_checker_registry.py"] = [
        "import pytest\n"
        "@pytest.mark.parametrize('covered', (False, True), ids=('ordinary', 'coverage'))\n"
        f"def {_BUILTIN}(covered):\n    raise AssertionError('collection only')\n"
    ]
    for relative, bodies in grouped.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(bodies))


def _collect(root: Path) -> set[str]:
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            str(_ROOT / path)
            for path in ("canonical-reference/src", "tools/quality/src", "tools/test-harness/src")
        ),
        PYTEST_ADDOPTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            refactoring.TEST_PLUGIN,
            "--collect-only",
            "-q",
            "--rootdir",
            str(root),
            "--import-mode=importlib",
            "tools",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return {line for line in completed.stdout.splitlines() if line.startswith("tools/")}


def test_should_select_only_reviewed_cases_when_the_actual_plugin_collects_mixed_modules(
    tmp_path: Path,
) -> None:
    # Given: Disposable modules preserve the real regression names without running their bodies.
    _fixture_modules(tmp_path)
    policy = tmp_path / refactoring.POLICY_PATH
    policy.parent.mkdir(parents=True)
    document = {
        "schema": "kamerton.development-verification/v1",
        "coverage": dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED),
    }
    policy.write_text(json.dumps(document))
    # When: Real pytest collection uses the real plugin, first suspended and then fully restored.
    suspended = _collect(tmp_path)
    document["coverage"] = dict.fromkeys(refactoring.UNITS, refactoring.ENFORCED)
    policy.write_text(json.dumps(document))
    restored = _collect(tmp_path)
    # Then: All ordinary nodes remain, only reviewed owners disappear, and restoration selects both.
    ordinary = {f"{relative}::{name}" for relative, name in (*_ORDINARY_CASES, *_UNKNOWN_CASES)}
    ordinary.add(
        f"tools/quality/tests/checker_controls/test_checker_registry.py::{_BUILTIN}[ordinary]"
    )
    measured = {f"{relative}::{name}" for relative, name in _COVERED_CASES}
    measured.add(
        "tools/quality/tests/coverage_core/test_coverage_gate.py::test_should_fail_when_measured_floor_is_low"
    )
    measured.add(
        f"tools/quality/tests/checker_controls/test_checker_registry.py::{_BUILTIN}[coverage]"
    )
    assert suspended == ordinary
    assert restored == ordinary | measured
