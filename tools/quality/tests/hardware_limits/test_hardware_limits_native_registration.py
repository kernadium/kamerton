"""Ordinary native diagnostic registration under the unchanged C++ aggregate guarantees."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from kamerton_build.adapters.cpp import rocm_root
from kamerton_quality import cli
from kamerton_quality.architecture_edges.architecture_edges_cpp_units import audit_cpp_layout
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    write_known_good_gate_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_model import (
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_ratchet import (
    compare_baseline,
    finding_identity,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput
from kamerton_quality.coverage_cpp import coverage_cpp
from kamerton_quality.gate_registry import (
    RegistryError,
    load_engine_ids,
    require_complete_component_census,
    validate_quality_registry,
)
from kamerton_quality.package_layouts.python_comparison_anchors import (
    declared_comparison_anchor_ids,
)
from kamerton_quality.source_audit.source_audit_cpp import audit_registered_cpp
from kamerton_quality.source_audit.source_budget_controls import (
    component_language,
    cpp_tidy_executable,
)
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipEntry,
    SourceOwnershipError,
    engine_source_owners,
    verify_engine_source_owners,
)
from kamerton_quality.source_ownership.source_ownership_roots import (
    HARDWARE_LIMITS_COMPONENT_ID,
    HARDWARE_LIMITS_PRODUCTION_SCOPES,
    HARDWARE_LIMITS_ROOT,
    HARDWARE_LIMITS_TEST_SCOPES,
    hardware_limits_designation,
    hardware_limits_selected,
    hardware_limits_source_paths,
)
from kamerton_smoke.native_probe_inputs import (
    DECLARATION,
    SOURCE_IDENTITY_HEADER,
    SOURCE_IDENTITY_TEMPLATE,
)

from tools.quality.tests.source_organization.source_budget_test_support import (
    BUDGETS,
    component,
    git_comparison_base,
)

_REPOSITORY = Path(__file__).resolve().parents[4]
_NATIVE_PRODUCTION_FILE_COUNT = 10
_NATIVE_TEST_FILE_COUNT = 3
_AGGREGATE_FIXTURE_PRODUCTION_FILE_COUNT = 11
_CPP_SUCCESSOR_COMPONENT_COUNT = 12


@pytest.mark.parametrize(
    "missing_component",
    [pytest.param(False, id="complete"), pytest.param(True, id="missing-engine")],
)
def test_should_admit_cpp_successor_only_when_every_engine_component_is_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_component: bool
) -> None:
    # Given: the exact serial cpp_kokkos successor with one component per registered engine.
    write_known_good_gate_fixture(Path(__file__).resolve().parents[4], tmp_path)
    engines = (
        "cpp_hip",
        "cpp_kokkos",
        "dotnet_educational",
        "dotnet_optimized",
        "python_triton",
        "rust_educational",
    )
    names = {
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *engines,
    }
    assert len(names) == _CPP_SUCCESSOR_COMPONENT_COUNT
    if missing_component:
        names.remove("cpp_kokkos")
    components = tuple(SimpleNamespace(component_id=name, gates={}) for name in sorted(names))
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: engines)
    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(cli, "run_registered_gates", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(cli, "run_source_tree_checks", lambda _root, *_checks: True)
    for name in (
        "verify_dependency_inventory",
        "check_dependency_document",
    ):
        monkeypatch.setattr(cli, name, lambda *_args: None)
    arguments = argparse.Namespace(
        repository_root=tmp_path,
        require_complete=True,
        comparison_ref=git_comparison_base(tmp_path),
    )
    # When: the existing complete aggregate reader checks the successor census.
    # Then: the exact successor passes and omission of its component still refuses.
    if missing_component:
        with pytest.raises(RegistryError, match="aggregate component or engine census differs"):
            cli._run_check(arguments)
    else:
        assert cli._run_check(arguments) == 0


def _write(root: Path, relative: str, content: str = "int probe();\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _diagnostic_tree(root: Path) -> dict[str, Any]:
    """One actual source per exact production/test scope, not a reportability assertion."""
    layout: dict[str, Any] = {
        "schema": "kamerton.cpp-package-layout/v1",
        "engines": [],
        "shared_packages": [{"path": "src/cpp/cryptography"}],
        "diagnostic_tools": [hardware_limits_designation()],
    }
    _write(root, "spec/cpp-package-layout.json", json.dumps(layout))
    for scope in (*HARDWARE_LIMITS_PRODUCTION_SCOPES, *HARDWARE_LIMITS_TEST_SCOPES):
        _write(root, scope if Path(scope).suffix else f"{scope}/probe.cpp")
    return layout


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "missing-template",
        "undeclared-template",
        "ambiguous",
        "wrong-consumer",
        "template-include",
    ],
    ids=(
        "none",
        "missing-template",
        "undeclared-template",
        "ambiguous",
        "wrong-consumer",
        "template-include",
    ),
)
def test_should_resolve_only_the_declared_generated_header_when_template_edges_are_audited(
    tmp_path: Path, fault: str
) -> None:
    # Given: the real producer's tracked template and one exact private generated include.
    layout = _diagnostic_tree(tmp_path)
    template = _write(tmp_path, SOURCE_IDENTITY_TEMPLATE, "#include <string_view>\n")
    _write(
        tmp_path, DECLARATION, json.dumps({"cpu-tests-on": {"paths": [SOURCE_IDENTITY_TEMPLATE]}})
    )
    consumer = f"{HARDWARE_LIMITS_ROOT}/common/source_identity.cpp"
    if fault == "wrong-consumer":
        consumer = f"{HARDWARE_LIMITS_ROOT}/cpu/src/probe.cpp"
    _write(tmp_path, consumer, f'#include "{SOURCE_IDENTITY_HEADER}"\n')
    if fault == "missing-template":
        template.unlink()
    elif fault == "undeclared-template":
        _write(tmp_path, DECLARATION, json.dumps({"cpu-tests-on": {"paths": []}}))
    elif fault == "ambiguous":
        _write(tmp_path, f"{HARDWARE_LIMITS_ROOT}/cpu/include/{SOURCE_IDENTITY_HEADER}")
    elif fault == "template-include":
        template.write_text('#include "unregistered_dependency.hpp"\n', encoding="utf-8")
    decision = json.loads((_REPOSITORY / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    selected = LayoutInput(
        tmp_path, layout, "spec/cpp-package-layout.json", frozenset(), decision, matrix
    )
    # When: the ordinary scanner follows the generated edge AND audits the tracked template.
    unit = next(
        row
        for row in audit_cpp_layout(selected)
        if row.context.unit_id == "cpp_shared:hardware_limits_native"
    )
    findings = [
        hit for edge in unit.edges if (hit := evaluate_edge(matrix, unit.context, edge)) is not None
    ]
    # Then: only the exact declared path is admitted; template includes cannot disappear.
    assert [hit.rule_id for hit in findings] == (
        [] if fault == "none" else ["ARCH_EDGE_UNCLASSIFIED"]
    )
    if fault == "template-include":
        assert findings[0].path == SOURCE_IDENTITY_TEMPLATE
    if template.exists() and fault != "undeclared-template":
        assert any(edge.path == SOURCE_IDENTITY_TEMPLATE for edge in unit.edges)


def test_should_require_the_registered_diagnostic_when_the_closed_component_census_is_checked() -> (
    None
):
    # Given: the actual closed registry and its unchanged engine identities.
    components = validate_quality_registry(_REPOSITORY / "spec/quality-gates.json", _REPOSITORY)
    engines = load_engine_ids(_REPOSITORY / "spec/engines.json")
    anchors = declared_comparison_anchor_ids(_REPOSITORY, engines)
    # When: the exact component cut is checked, followed by a missing diagnostic member.
    require_complete_component_census(components, engines, comparison_anchors=anchors)
    with pytest.raises(RegistryError, match="census differs"):
        require_complete_component_census(
            tuple(row for row in components if row.component_id != HARDWARE_LIMITS_COMPONENT_ID),
            engines,
            comparison_anchors=anchors,
        )
    # Then: the diagnostic is not an engine or a relaxation for arbitrary extra members.
    assert HARDWARE_LIMITS_COMPONENT_ID not in engines
    diagnostic = next(row for row in components if row.component_id == HARDWARE_LIMITS_COMPONENT_ID)
    with pytest.raises(RegistryError, match="census differs"):
        require_complete_component_census(
            (*components, replace(diagnostic, component_id="unregistered_diagnostic")),
            engines,
            comparison_anchors=anchors,
        )


def test_should_classify_the_exact_support_header_as_test_when_native_scopes_are_enumerated(
    tmp_path: Path,
) -> None:
    # Given: one source in every declared scope, including the exact shared test header.
    _diagnostic_tree(tmp_path)
    # When: the native source census runs.
    production, tests = hardware_limits_source_paths(tmp_path)
    # Then: ten production and three test files are disjoint; no exclusion was introduced.
    assert len(production) == _NATIVE_PRODUCTION_FILE_COUNT
    assert len(tests) == _NATIVE_TEST_FILE_COUNT
    assert set(production).isdisjoint(tests)
    assert tmp_path / HARDWARE_LIMITS_TEST_SCOPES[0] in tests
    for name in ("source_identity.cpp", "source_identity.hpp"):
        assert tmp_path / HARDWARE_LIMITS_ROOT / "common" / name in production


def test_should_use_existing_cpp_controls_when_the_native_diagnostic_is_registered() -> None:
    # Given: the exact new ordinary component, not a separately weakened source profile.
    components = validate_quality_registry(_REPOSITORY / "spec/quality-gates.json", _REPOSITORY)
    diagnostic = next(row for row in components if row.component_id == HARDWARE_LIMITS_COMPONENT_ID)
    # When: the existing source-budget controller selects its language and native tool.
    language = component_language(diagnostic)
    executable = cpp_tidy_executable(_REPOSITORY, diagnostic)
    # Then: the same pinned C++ control and 80/10 ceilings apply without another profile.
    assert language == "cpp"
    assert executable == str(rocm_root(os.environ) / "lib/llvm/bin/clang-tidy")
    assert (diagnostic.source_budgets.function_lines, diagnostic.source_budgets.mccabe) == (80, 10)


def test_should_refuse_unscoped_source_when_the_native_census_finds_a_planted_file(
    tmp_path: Path,
    cpp_suffix: str,
) -> None:
    # Given: an otherwise complete unit with one newly planted unregistered source.
    _diagnostic_tree(tmp_path)
    _write(tmp_path, f"{HARDWARE_LIMITS_ROOT}/unregistered{cpp_suffix}")
    # When: the same production census entry point enumerates it.
    with pytest.raises(ValueError, match="outside declared scopes"):
        # Then: the source cannot silently disappear from the denominator.
        hardware_limits_source_paths(tmp_path)


@pytest.mark.parametrize(
    "registered",
    (
        pytest.param(False, id="layout-without-component"),
        pytest.param(True, id="component-without-layout"),
    ),
)
def test_should_refuse_disconnected_selection_when_native_layout_and_component_disagree(
    tmp_path: Path,
    registered: bool,
) -> None:
    # Given: one side of the ordinary diagnostic activation is deliberately missing.
    layout = _diagnostic_tree(tmp_path)
    layout["diagnostic_tools"] = [] if registered else [hardware_limits_designation()]
    _write(tmp_path, "spec/cpp-package-layout.json", json.dumps(layout))
    components = [{"component_id": HARDWARE_LIMITS_COMPONENT_ID}] if registered else []
    _write(tmp_path, "spec/quality-gates.json", json.dumps({"components": components}))
    # When: the actual selection helper joins the existing registry and layout.
    with pytest.raises(ValueError, match="registration/layout selection differs"):
        # Then: neither a missing member nor deleted scopes can hide owned source.
        hardware_limits_selected(tmp_path)


@pytest.mark.parametrize(
    "scope",
    (
        pytest.param("common/publication.cpp", id="production-exact-file"),
        pytest.param("common/source_identity.cpp", id="identity-exact-source"),
        pytest.param("common/source_identity.hpp", id="identity-exact-header"),
        pytest.param("common/publication_test_support.hpp", id="test-exact-file"),
    ),
)
def test_should_refuse_a_directory_prefix_when_the_scope_designates_an_exact_file(
    tmp_path: Path,
    scope: str,
) -> None:
    # Given: an exact file scope replaced by a directory containing a planted source.
    _diagnostic_tree(tmp_path)
    (tmp_path / HARDWARE_LIMITS_ROOT / scope).unlink()
    _write(tmp_path, f"{HARDWARE_LIMITS_ROOT}/{scope}/hidden.hpp")
    # When: the real native census classifies this disguised prefix.
    with pytest.raises(ValueError, match="outside declared scopes"):
        # Then: exact production/test file designations never expand into directory exclusions.
        hardware_limits_source_paths(tmp_path)


@pytest.mark.parametrize(
    ("header", "expected_rule"),
    (
        pytest.param("src/cpp/cryptography/include/hash.hpp", None, id="approved-cryptography"),
        pytest.param(
            "src/cpp/hip/include/math.hpp", "ARCH_EDGE_ENGINE_IMPORT", id="illegal-engine-math"
        ),
        pytest.param(
            "src/cpp/optimizer/include/math.hpp",
            "ARCH_EDGE_UNCLASSIFIED",
            id="illegal-shared-numerics",
        ),
        pytest.param(
            "canonical-reference/math.hpp", "ARCH_EDGE_UNCLASSIFIED", id="illegal-reference-math"
        ),
    ),
)
def test_should_restrict_numerical_imports_when_the_diagnostic_unit_has_a_direct_include(
    tmp_path: Path,
    header: str,
    expected_rule: str | None,
    cpp_suffix: str,
) -> None:
    # Given: the exact diagnostic scopes and one approved or planted illegal direct include.
    layout = _diagnostic_tree(tmp_path)
    layout["engines"] = [
        {
            "engine_id": "cpp_hip",
            "package": {"production_roots": ["src/cpp/hip/include"]},
            "facade_paths": [{"facade_id": "kernels", "paths": ["src/cpp/hip/include"]}],
        }
    ]
    layout["shared_packages"].append({"path": "src/cpp/optimizer"})
    _write(tmp_path, header)
    _write(
        tmp_path,
        f"{HARDWARE_LIMITS_ROOT}/cpu/src/adjacent{cpp_suffix}",
        f'#include "{(tmp_path / header).as_posix()}"\n',
    )
    decision = json.loads((_REPOSITORY / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    selected = LayoutInput(
        tmp_path, layout, "spec/cpp-package-layout.json", frozenset(), decision, matrix
    )
    # When: the actual C++ scanner and existing edge decision evaluate the unit.
    unit = next(
        row
        for row in audit_cpp_layout(selected)
        if row.context.unit_id == f"cpp_shared:{HARDWARE_LIMITS_COMPONENT_ID}"
    )
    findings = [
        finding
        for edge in unit.edges
        if (finding := evaluate_edge(matrix, unit.context, edge)) is not None
    ]
    differences = compare_baseline(
        [finding_identity(unit.context.unit_id, "cpp", finding) for finding in findings], {}
    )
    # Then: CppCryptography alone is admitted; engine/reference/shared numerical imports refuse.
    assert [finding.rule_id for finding in findings] == (
        [] if expected_rule is None else [expected_rule]
    )
    assert len(differences) == len(findings)


def test_should_count_the_native_sources_once_when_the_cpp_aggregate_is_projected(
    tmp_path: Path,
    cpp_suffix: str,
) -> None:
    # Given: a closed native unit plus the existing C++ roots and no claimed nonreportable files.
    _diagnostic_tree(tmp_path)
    for scope in (*coverage_cpp.CPP_PRODUCTION_ROOTS, *coverage_cpp.CPP_TEST_ROOTS):
        (tmp_path / scope).mkdir(parents=True, exist_ok=True)
    _write(tmp_path, "src/cpp/contracts/source/probe.cpp")
    planted = _write(tmp_path, f"{HARDWARE_LIMITS_ROOT}/cpu/src/adjacent{cpp_suffix}")
    _write(tmp_path, coverage_cpp.CPP_NONREPORTABLE_PATH, '{"files":[],"revision":1}')
    owners = (
        *tuple(
            SourceOwnershipEntry(scope, "shared") for scope in coverage_cpp.CPP_PRODUCTION_ROOTS
        ),
        SourceOwnershipEntry(HARDWARE_LIMITS_ROOT, "shared"),
    )
    # When: the existing C++ aggregate census is built.
    census = coverage_cpp.build_cpp_census(tmp_path, owners)
    # Then: all native production remains reportable until actual measured classification.
    assert len(census.production) == _AGGREGATE_FIXTURE_PRODUCTION_FILE_COUNT + 1
    assert len(census.reportable) == _AGGREGATE_FIXTURE_PRODUCTION_FILE_COUNT + 1
    assert len(census.tests) == _NATIVE_TEST_FILE_COUNT
    assert census.nonreportable == ()
    assert {row.owner for row in census.production} == {"shared"}
    assert planted.relative_to(tmp_path).as_posix() in {row.path for row in census.reportable}


def test_should_audit_native_source_when_an_oversize_alternate_suffix_is_planted(
    tmp_path: Path,
    cpp_suffix: str,
) -> None:
    # Given: an actual native source one code line beyond the unchanged module ceiling.
    _diagnostic_tree(tmp_path)
    planted = _write(
        tmp_path,
        f"{HARDWARE_LIMITS_ROOT}/cpu/src/oversize{cpp_suffix}",
        "".join(f"extern int value_{index};\n" for index in range(BUDGETS.source_lines + 1)),
    )
    # When: the existing registered audit enumerates the native diagnostic unit.
    findings = audit_registered_cpp(tmp_path, (component(HARDWARE_LIMITS_COMPONENT_ID, "cpp"),))
    # Then: every C/C++ spelling is also owned and cannot evade the same size guard.
    assert [(row.path, row.rule_id) for row in findings] == [(planted, "SOURCE_MODULE_SIZE")]


def test_should_reject_wrong_engine_owner_when_an_alternate_cpp_suffix_is_planted(
    tmp_path: Path,
    cpp_suffix: str,
) -> None:
    # Given: complete engine roots plus an alternate-suffix source falsely declared shared.
    owners = engine_source_owners(("cpp_hip",))
    for scope in owners:
        _write(tmp_path, f"{scope}/probe.cpp")
    planted = _write(tmp_path, f"src/cpp/hip/include/adjacent{cpp_suffix}")
    entries = tuple(SourceOwnershipEntry(scope, owner) for scope, owner in owners.items())
    entries = (*entries, SourceOwnershipEntry(planted.relative_to(tmp_path).as_posix(), "shared"))
    # When: the existing ownership verifier independently enumerates engine sources.
    # Then: an extra header or source cannot hide a wrong owner behind its spelling.
    with pytest.raises(SourceOwnershipError, match="engine source owner differs"):
        verify_engine_source_owners(tmp_path, entries, ("cpp_hip",))
