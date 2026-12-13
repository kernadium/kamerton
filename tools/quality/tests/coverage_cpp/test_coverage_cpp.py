"""The C++ row's census and LLVM adapter (COV-001): absolute exports, admitted tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.coverage_core.coverage_source import CensusFile, CoverageCounts
from kamerton_quality.coverage_cpp import (
    coverage_cpp,
    coverage_cpp_environment,
    coverage_cpp_input,
    coverage_cpp_mutations,
)
from kamerton_quality.gate_registry import load_json_object
from kamerton_quality.source_ownership.source_ownership import SourceOwnershipEntry
from kamerton_quality.source_ownership.source_ownership_roots import hardware_limits_selected

_SHARED = "src/cpp/contracts/source/shared.cpp"
_ENGINE = "src/cpp/hip/source/engine.cpp"
_LISTED = "src/cpp/hip/include/declarations.hpp"
_TEST = "src/cpp/test/shared_tests.cpp"
_OWNERS = tuple(
    SourceOwnershipEntry(root, "engine:cpp_hip" if root.startswith("src/cpp/hip/") else "shared")
    for root in coverage_cpp.CPP_PRODUCTION_ROOTS
)


def _write(root: Path, relative: str, content: bytes = b"int value() { return 1; }\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _tree(root: Path) -> Path:
    for declared in (*coverage_cpp.CPP_PRODUCTION_ROOTS, *coverage_cpp.CPP_TEST_ROOTS):
        (root / declared).mkdir(parents=True, exist_ok=True)
    for relative in (_SHARED, _ENGINE, _TEST):
        _write(root, relative)
    _write(root, _LISTED, b"int declaration();\n")
    row = {"path": _LISTED, "reason": "declaration only"}
    manifest = rfc8785.dumps(cast(Any, {"files": [row], "revision": 1}))
    _write(root, coverage_cpp.CPP_NONREPORTABLE_PATH, manifest)
    _write(root, "src/cpp/hip/CMakeLists.txt", b"project(fixture)\n")
    return root


def _counts(covered: int = 3) -> CoverageCounts:
    return CoverageCounts(covered, 4, 1, 2)


def _export(
    root: Path, rows: tuple[tuple[str, CoverageCounts], ...] | None = None
) -> dict[str, object]:
    default = ((_SHARED, _counts()), (_ENGINE, _counts(4)), (_TEST, _counts(2)))
    return coverage_cpp_mutations.export_document(root, rows if rows is not None else default)


def test_should_split_production_tests_and_listed_files_when_the_census_is_built(
    tmp_path: Path,
) -> None:
    # Given: a C++ tree with shared and engine sources, one listed header and one test
    root = _tree(tmp_path)
    # When: the complete census and its reportable projection are built
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    # Then: tests stay out of production and the listed header leaves only the reportable set
    assert [(item.path, item.owner) for item in census.production] == [
        (_SHARED, "shared"),
        (_LISTED, "engine:cpp_hip"),
        (_ENGINE, "engine:cpp_hip"),
    ]
    assert [item.path for item in census.tests] == [_TEST]
    assert [item.path for item in census.reportable] == [_SHARED, _ENGINE]


def test_should_keep_shared_tests_separate_when_production_roots_are_selected() -> None:
    # Given: the two-engine C++ source census roots
    # When: production and test roots are compared
    # Then: shared tests are disjoint from every production prefix
    assert all(
        not test.startswith(f"{production}/")
        for production in coverage_cpp.CPP_PRODUCTION_ROOTS
        for test in coverage_cpp.CPP_TEST_ROOTS
    )


def test_should_bind_actual_roots_when_the_selected_cov_profile_matches() -> None:
    # Given: the installed two-engine C++ profile (26 production, 8 test roots)
    root = Path(__file__).resolve().parents[4]
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    cpp = cast(dict[str, Any], decision["denominator"])["cpp"]
    diagnostics_active = hardware_limits_selected(root)
    assert cpp["production_roots"] == list(coverage_cpp.CPP_PRODUCTION_ROOTS)
    assert cpp["test_roots"] == list(coverage_cpp.CPP_TEST_ROOTS)
    # When: the guard binds the selected collection to this COV root profile
    coverage_cpp_environment.require_cov_roots(decision, diagnostics_active=diagnostics_active)
    # Then: one production-root drift refuses
    cpp["production_roots"].pop()
    with pytest.raises(coverage_cpp.CppMissingSourceReportError, match="COV C\\+\\+ roots differ"):
        coverage_cpp_environment.require_cov_roots(decision, diagnostics_active=diagnostics_active)


def test_should_refuse_single_cpp_engine_census_when_kokkos_is_absent(tmp_path: Path) -> None:
    # Given: the live COV-001 root declaration and a partial cpp_hip-only engine tuple
    root = Path(__file__).resolve().parents[4]
    decision = (root / "spec/decisions/COV-001.json").read_bytes()
    _write(tmp_path, "spec/decisions/COV-001.json", decision)
    # When: build_census is called with cpp_hip registered without cpp_kokkos
    with pytest.raises(
        coverage_cpp.CppMissingSourceReportError,
        match=r"requires both cpp_hip and cpp_kokkos",
    ):
        # Then: single-engine C++ census is refused
        coverage_cpp_input.build_census(
            tmp_path, tmp_path / "spec/source-ownership.json", ("cpp_hip",)
        )


def test_should_check_stamped_roots_before_census_when_the_cov_leaf_drifts(tmp_path: Path) -> None:
    # Given: a current COV root leaf changed independently of the collector and no source tree
    root = Path(__file__).resolve().parents[4]
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    cpp = cast(dict[str, Any], decision["denominator"])["cpp"]
    cpp["production_roots"].pop()
    _write(tmp_path, "spec/decisions/COV-001.json", rfc8785.dumps(cast(Any, decision)))
    # When: the actual production census entry point receives the drifted leaf
    with pytest.raises(coverage_cpp.CppMissingSourceReportError, match="COV C\\+\\+ roots differ"):
        # Then: the guard fires before ownership or source enumeration could mask this drift
        coverage_cpp_input.build_census(tmp_path, tmp_path / "spec/source-ownership.json", ())


def test_should_count_shared_sources_once_when_both_registered_engines_have_coverage(
    tmp_path: Path,
) -> None:
    # Given: exact roots, two engines, shared configuration/runner files and one shared test
    production = coverage_cpp.CPP_PRODUCTION_ROOTS
    for declared in (*production, *coverage_cpp.CPP_TEST_ROOTS):
        (tmp_path / declared).mkdir(parents=True, exist_ok=True)
    shared = "src/cpp/configuration/source/shared.cpp"
    runner_header = "src/cpp/runner/include/kamerton/runner/selftest.hpp"
    runner_source = "src/cpp/runner/source/selftest.cpp"
    hip = "src/cpp/hip/source/engine.cpp"
    kokkos = "src/cpp/kokkos/source/engine.cpp"
    test = "src/cpp/configuration/tests/shared_tests.cpp"
    for relative in (shared, runner_header, runner_source, hip, kokkos, test):
        _write(tmp_path, relative)
    _write(tmp_path, coverage_cpp.CPP_NONREPORTABLE_PATH, b'{"files":[],"revision":1}')
    owners = tuple(
        SourceOwnershipEntry(
            path,
            "engine:cpp_hip"
            if path.startswith("src/cpp/hip/")
            else "engine:cpp_kokkos"
            if path.startswith("src/cpp/kokkos/")
            else "shared",
        )
        for path in production
    )
    # When: the existing census/parser/projector processes one two-engine LLVM export
    census = coverage_cpp.build_cpp_census(tmp_path, owners)
    counts = _counts()
    report = coverage_cpp.parse_llvm_report(
        _export(
            tmp_path,
            tuple(
                (path, counts)
                for path in sorted((shared, runner_header, runner_source, hip, kokkos, test))
            ),
        ),
        census,
        tmp_path,
    )
    contribution = coverage_cpp.project_cpp_coverage(
        report, ("cpp_hip", "cpp_kokkos"), include_in_aggregate=True
    )
    # Then: tests are excluded, shared units appear once and each engine keeps its own units
    assert [source.path for source in census.tests] == [test]
    assert {item.source.path for item in report.files} == {
        shared,
        runner_header,
        runner_source,
        hip,
        kokkos,
    }
    assert {
        row.path: row.owner for row in census.production if row.path.startswith("src/cpp/runner/")
    } == {
        runner_header: "shared",
        runner_source: "shared",
    }
    assert contribution.counts == counts + counts + counts + counts + counts
    assert contribution.engine_counts == {"cpp_hip": counts, "cpp_kokkos": counts}


@pytest.mark.parametrize(
    ("arrange", "rule_id"),
    (
        pytest.param(
            lambda root: _write(root, "src/cpp/hip/tools/generator.cpp"),
            "COV001_CPP_MISSING_SOURCE_REPORT",
            id="source-outside-declared-roots",
        ),
        pytest.param(
            lambda root: (root / "src/cpp/contracts/alias.cpp").symlink_to(root / _SHARED),
            "COV001_CPP_NONDETERMINISTIC_PATH",
            id="symlinked-source",
        ),
        pytest.param(
            lambda root: _write(
                root, coverage_cpp.CPP_NONREPORTABLE_PATH, b'{"files":[], "revision":1}'
            ),
            "COV001_CPP_UNBOUND_EXCLUSION",
            id="noncanonical-manifest",
        ),
    ),
)
def test_should_refuse_the_census_when_the_tree_or_manifest_is_not_exact(
    tmp_path: Path, arrange: Callable[[Path], object], rule_id: str
) -> None:
    # Given: a valid C++ tree changed in one census-bearing way
    root = _tree(tmp_path)
    arrange(root)
    # When: the census is built
    with pytest.raises(coverage_cpp.CppCoverageError) as refusal:
        coverage_cpp.build_cpp_census(root, _OWNERS)
    # Then: the refusal carries the C++ rule for that defect
    assert refusal.value.rule_id == rule_id


def test_should_keep_path_membership_when_a_listed_source_changes(
    tmp_path: Path,
) -> None:
    # Given: a listed header whose current declaration bytes have changed
    root = _tree(tmp_path)
    _write(root, _LISTED, b"int current_declaration();\n")
    # When: the census resolves path-only membership and actual current content
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    report = coverage_cpp.parse_llvm_report(_export(root), census, root)
    # Then: no static digest refresh is needed, but the actual source remains bound
    assert census.nonreportable[0].byte_count == len(b"int current_declaration();\n")
    assert _LISTED not in {row.source.path for row in report.files}


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(".hip", id="hip-extension"),
        pytest.param(".cpp", id="hip-mode-cpp"),
    ],
)
def test_should_keep_the_complete_census_when_declared_hip_mode_units_emit_no_maps(
    tmp_path: Path, suffix: str
) -> None:
    # Given: path-only manifest rows, including a HIP-mode .cpp unit;
    # compile-mode evidence is part of its protected registration, not inferred
    # from the suffix by this already-existing canonical manifest adapter.
    root = _tree(tmp_path)
    provider = f"src/cpp/hip/source/provider{suffix}"
    _write(root, provider)
    manifest = root / coverage_cpp.CPP_NONREPORTABLE_PATH
    document = load_json_object(manifest)
    rows = cast(list[dict[str, object]], document["files"])
    rows.append({"path": provider})
    rows.sort(key=lambda row: str(row["path"]))
    manifest.write_bytes(rfc8785.dumps(cast(Any, document)))
    # When: the ordinary census and export parser authenticate these exact rows
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    coverage_cpp.parse_llvm_report(_export(root), census, root)
    # Then: compiler-nonreportable units remain production, never source exclusions,
    # and an actually mapped declaration fails even when its suffix is .cpp.
    assert provider in {item.path for item in census.production}
    assert provider in {item.path for item in census.nonreportable}
    exported = tuple((path, _counts()) for path in sorted((_SHARED, _ENGINE, provider, _TEST)))
    with pytest.raises(coverage_cpp.CppMissingSourceReportError, match=provider) as refusal:
        coverage_cpp.parse_llvm_report(_export(root, exported), census, root)
    assert coverage_cpp.CPP_NONREPORTABLE_PATH in str(refusal.value)


def test_should_count_only_reportable_production_when_the_export_names_tests_too(
    tmp_path: Path,
) -> None:
    # Given: an absolute-path export naming two reportable sources and one admitted test
    root = _tree(tmp_path)
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    # When: the export is normalized
    report = coverage_cpp.parse_llvm_report(_export(root), census, root)
    # Then: the language total holds the two reportable files, and all three stay in the export
    assert report.counts == CoverageCounts(7, 8, 2, 4)
    assert [path for path, _counts_value in report.exported] == [_SHARED, _ENGINE, _TEST]


@pytest.mark.parametrize(
    ("rows", "rule_id"),
    (
        pytest.param(
            ((_SHARED, _counts()), (_TEST, _counts())),
            "COV001_CPP_MISSING_SOURCE_REPORT",
            id="reportable-absent",
        ),
        pytest.param(
            ((_SHARED, _counts()), (_LISTED, _counts()), (_ENGINE, _counts())),
            "COV001_CPP_MISSING_SOURCE_REPORT",
            id="listed-file-reported",
        ),
        pytest.param(
            (
                (_SHARED, _counts()),
                ("src/cpp/hip/source/ghost.cpp", _counts()),
                (_ENGINE, _counts()),
            ),
            "COV001_CPP_NONDETERMINISTIC_PATH",
            id="outside-census",
        ),
        pytest.param(
            ((_ENGINE, _counts()), (_SHARED, _counts())),
            "COV001_CPP_NONDETERMINISTIC_PATH",
            id="unsorted",
        ),
        pytest.param(
            ((_SHARED, CoverageCounts(1, 1, 0, 0)), (_ENGINE, CoverageCounts(1, 1, 0, 0))),
            "COV001_CPP_BRANCH_DATA_MISSING",
            id="no-branches",
        ),
    ),
)
def test_should_refuse_the_export_when_its_file_set_differs_from_the_census(
    tmp_path: Path, rows: tuple[tuple[str, CoverageCounts], ...], rule_id: str
) -> None:
    # Given: a census and an export whose file set or branch data breaks one adapter rule
    root = _tree(tmp_path)
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    # When: the export is normalized
    with pytest.raises(coverage_cpp.CppCoverageError) as refusal:
        coverage_cpp.parse_llvm_report(_export(root, rows), census, root)
    # Then: the refusal names the C++ rule for that difference
    assert refusal.value.rule_id == rule_id


@pytest.mark.parametrize(
    ("mutate", "rule_id"),
    (
        pytest.param(
            lambda document: document.update({"cargo_llvm_cov": {}}),
            "COV001_CPP_MISSING_SOURCE_REPORT",
            id="top-level-field",
        ),
        pytest.param(
            lambda document: document.update({"version": "2.0.1"}),
            "COV001_CPP_MISSING_SOURCE_REPORT",
            id="format-version",
        ),
        pytest.param(
            lambda document: document["data"][0]["totals"]["lines"].update({"covered": 0}),
            "COV001_CPP_BRANCH_DATA_MISSING",
            id="totals-differ",
        ),
        pytest.param(
            lambda document: document["data"][0]["files"][0]["summary"]["regions"].pop(
                "notcovered"
            ),
            "COV001_CPP_BRANCH_DATA_MISSING",
            id="nested-field-missing",
        ),
        pytest.param(
            lambda document: document["data"][0]["files"][0]["summary"]["branches"].update(
                {"notcovered": 5}
            ),
            "COV001_CPP_BRANCH_DATA_MISSING",
            id="branch-counts-contradict",
        ),
        pytest.param(
            lambda document: document["data"][0]["files"][0].update(
                {"filename": "relative/shared.cpp"}
            ),
            "COV001_CPP_NONDETERMINISTIC_PATH",
            id="relative-filename",
        ),
    ),
)
def test_should_refuse_the_export_when_its_shape_differs_from_the_pinned_format(
    tmp_path: Path, mutate: Callable[[Any], object], rule_id: str
) -> None:
    # Given: a valid export with one pinned-format field changed
    root = _tree(tmp_path)
    census = coverage_cpp.build_cpp_census(root, _OWNERS)
    document = _export(root)
    mutate(document)
    # When: the export is normalized
    with pytest.raises(coverage_cpp.CppCoverageError) as refusal:
        coverage_cpp.parse_llvm_report(document, census, root)
    # Then: the refusal happens before any numeric projection, under the format's rule
    assert refusal.value.rule_id == rule_id


def test_should_project_the_same_semantics_when_two_workspaces_collect_the_same_tree(
    tmp_path: Path,
) -> None:
    # Given: the same C++ tree collected in two differently named workspaces
    first, second = _tree(tmp_path / "first"), _tree(tmp_path / "second-clone")
    reports = [
        coverage_cpp.parse_llvm_report(
            _export(root), coverage_cpp.build_cpp_census(root, _OWNERS), root
        )
        for root in (first, second)
    ]
    # When: each report is rendered as its governed semantic projection
    projections = {coverage_cpp.semantic_llvm_report(report) for report in reports}
    # Then: the workspace prefix never enters the replay identity
    assert len(projections) == 1


def test_should_admit_cpp_units_to_the_aggregate_when_cpp_hip_is_registered(
    tmp_path: Path,
) -> None:
    # Given: the same export under pre-registration (all shared) and registered ownership
    root = _tree(tmp_path)
    shared = tuple(SourceOwnershipEntry(item.path, "shared") for item in _OWNERS)
    reports = [
        coverage_cpp.parse_llvm_report(
            _export(root), coverage_cpp.build_cpp_census(root, owners), root
        )
        for owners in (shared, _OWNERS)
    ]
    # When: each report is projected with its engine registry
    before = coverage_cpp_input.coverage_contributions(reports[0], ())
    registered = coverage_cpp_input.coverage_contributions(reports[1], ("cpp_hip",))
    # Then: C++ is informational before registration and owns its engine floor after it
    assert [item.include_in_aggregate for item in (*before, *registered)] == [False, True]
    assert registered[0].engine_counts["cpp_hip"] == CoverageCounts(4, 4, 1, 2)


def test_should_refuse_projection_when_an_owner_is_not_a_registered_engine() -> None:
    # Given: a reportable file owned by an engine the registry does not list
    stray = CensusFile("src/cpp/hip/source/stray.cpp", 1, "0" * 64, "engine:unregistered")
    report = coverage_cpp.CppCoverageReport(
        (coverage_cpp.CppFileCoverage(stray, _counts()),), _counts()
    )
    # When: the report is projected against the registered engines
    with pytest.raises(
        coverage_cpp.CppMissingSourceReportError, match=r"unknown C\+\+ coverage owner"
    ):
        # Then: an unregistered owner never contributes units
        coverage_cpp.project_cpp_coverage(report, ("cpp_hip",), include_in_aggregate=True)
