"""Existing LLVM/native adapter composition, custody and refusal controls."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_mutations
from kamerton_quality.coverage_evidence import coverage_raw_bindings as bindings
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure, coverage_outer
from kamerton_quality.coverage_julia import coverage_julia as julia
from kamerton_quality.coverage_julia import coverage_julia_bridge as bridge
from kamerton_quality.coverage_julia import coverage_julia_input as integration
from kamerton_quality.coverage_julia import coverage_julia_mutations
from kamerton_quality.coverage_rust import coverage_rust_lifecycle
from kamerton_quality.source_ownership.source_ownership import SourceOwnershipEntry

_ENGINES = ("julia",)
_OWNERS = (SourceOwnershipEntry(bridge.BRIDGE_ROOT, "engine:julia"),)
_POLICY: dict[str, object] = {
    "owner": "engine:julia",
    "production_files": [bridge.BRIDGE_SOURCE],
    "per_file_units": {
        "total_units": "summary.lines.count + summary.branches.count",
        "covered_units": "summary.lines.covered + summary.branches.covered",
    },
}


def _write(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _bridge_report(root: Path) -> coverage_cpp.CppCoverageReport:
    _write(root, bridge.BRIDGE_SOURCE, b"int fixture() { return 1; }\n")
    _write(root, f"{bridge.BRIDGE_ROOT}/CMakeLists.txt", b"project(fixture)\n")
    census = bridge.build_census(root, _OWNERS)
    document = coverage_cpp_mutations.export_document(
        root, ((bridge.BRIDGE_SOURCE, CoverageCounts(1, 2, 1, 2)),)
    )
    return coverage_cpp.parse_llvm_report(document, census, root)


def test_should_refuse_extra_bridge_source_when_an_adjacent_cpp_suffix_is_present(
    tmp_path: Path, adjacent_cpp_suffix: str
) -> None:
    # Given: the supported bridge TU and one undeclared adjacent C/C++ source.
    _bridge_report(tmp_path)
    _write(tmp_path, f"{bridge.BRIDGE_ROOT}/adjacent{adjacent_cpp_suffix}", b"int extra;\n")
    # When: the same source census visits the complete bridge root.
    with pytest.raises(
        bindings.CoverageArtifactError, match="bridge source/once-owned census differs"
    ):
        # Then: the additional source is rejected, never omitted or an AttributeError.
        bridge.build_census(tmp_path, _OWNERS)


@pytest.mark.parametrize(
    "policy",
    (
        pytest.param(None, id="missing-policy"),
        pytest.param({}, id="missing-unit"),
        pytest.param({"per_file_units": {}}, id="missing-expressions"),
        pytest.param(
            {
                **_POLICY,
                "per_file_units": {"total_units": [], "covered_units": {}},
            },
            id="non-string-expressions",
        ),
    ),
)
def test_should_refuse_undeclared_units_when_bridge_projection_has_no_selected_contract(
    policy: dict[str, object] | None,
) -> None:
    # Given: an absent or malformed unit rather than a declared contract choice
    # When: the existing follower resolves the selected bridge denominator
    with pytest.raises(bindings.CoverageArtifactError):
        bridge.declared_unit(policy)
    # Then: line or branch units are never guessed
    assert bridge.declared_unit(_POLICY) == "executable_lines_and_branches"


@pytest.mark.parametrize(
    "unit,counts",
    (
        pytest.param("executable_lines", CoverageCounts(1, 2, 0, 0), id="lines-only"),
        pytest.param(
            "executable_lines_and_branches", CoverageCounts(1, 2, 1, 2), id="lines-and-branches"
        ),
    ),
)
def test_should_count_bridge_once_when_native_and_llvm_reports_join_one_julia_language(
    tmp_path: Path,
    unit: str,
    counts: CoverageCounts,
) -> None:
    # Given: the existing native fixture and strict LLVM export for its one owned TU
    raw, census = coverage_julia_mutations.fixture(tmp_path)
    native = julia.parse_lcov_report(raw, census, tmp_path)
    llvm = _bridge_report(tmp_path)
    selected = integration.JuliaCollectedReports(native, b"llvm", llvm, unit, {})
    # When: normalization projects both sources into their genuine language and engine
    contributions = integration.coverage_contributions(selected, _ENGINES)
    # Then: the bridge is not a second language or a C++ family source
    assert len(contributions) == 1
    assert contributions[0].language_id == "julia"
    assert contributions[0].counts == native.counts + counts
    assert contributions[0].engine_counts["julia"] == (CoverageCounts(1, 1, 0, 0) + counts)
    assert [item["path"] for item in contributions[0].files].count(bridge.BRIDGE_SOURCE) == 1


def test_should_bind_both_cli_inputs_when_the_serial_registered_commands_are_composed() -> None:
    # Given: existing native and bridge command identities and an unchanged base verifier
    verify = {"argv": ["verify", "--output-root", "out"], "id": "coverage_verify"}
    rule = Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json"
    execution = json.loads(rule.read_bytes())["execution"]
    # When: the active engine follower joins its serial commands
    commands = integration.with_julia_commands((verify,), execution, _ENGINES)
    # Then: each collector is present once and both inputs must reach verification
    assert tuple(item["id"] for item in commands[:-1]) == integration.JULIA_COMMAND_IDS
    assert commands[-1]["argv"] == [
        "verify",
        "--input",
        julia.JULIA_CLI_INPUT,
        "--input",
        integration.JULIA_BRIDGE_CLI_INPUT,
        "--output-root",
        "out",
    ]
    for command in commands[:-1]:
        coverage_execution.require_runner_environment(command)
    assert integration.with_julia_commands((verify,), {}, ()) == (verify,)


def test_should_authenticate_prior_raw_when_the_bridge_export_is_bound(tmp_path: Path) -> None:
    # Given: exact preceding Python/native raw bytes
    _write(tmp_path, bindings.PYTHON_RAW_PATH, b"python")
    _write(tmp_path, bindings.JULIA_RAW_PATH, b"native")
    _write(tmp_path, bridge.BRIDGE_RAW_PATH, b"llvm")
    previous = bindings.updated_raw_binding(
        tmp_path,
        bindings.JULIA_COLLECTION_COMMAND_ID,
        bindings.receipt_raw_binding(tmp_path, False),
    )
    # When: the export joins custody, then the previous native bytes are mutated
    complete = bindings.updated_raw_binding(tmp_path, bridge.BRIDGE_COMMAND_IDS[-1], previous)
    _write(tmp_path, bindings.JULIA_RAW_PATH, b"changed")
    with pytest.raises(bindings.CoverageArtifactError):
        bindings.updated_raw_binding(tmp_path, bridge.BRIDGE_COMMAND_IDS[-1], previous)
    # Then: the exact two independent raw identities were retained, not one substituted report
    assert isinstance(complete, dict)
    assert set(complete) == {"python", "julia", "julia_reactant_bridge"}


def test_should_refuse_cross_family_ownership_when_the_bridge_census_is_built(
    tmp_path: Path,
) -> None:
    # Given: the actual one-TU source, incorrectly labelled a C++ engine
    _bridge_report(tmp_path)
    # When: the existing ownership mapper encounters the foreign owner
    with pytest.raises(bindings.CoverageArtifactError, match="once-owned"):
        bridge.build_census(tmp_path, (SourceOwnershipEntry(bridge.BRIDGE_ROOT, "engine:cpp_hip"),))
    # Then: the valid source remains owned once by the public Julia engine.
    assert bridge.build_census(tmp_path, _OWNERS).production[0].owner == "engine:julia"


@pytest.mark.parametrize(
    "mutation_id",
    (
        pytest.param("COV001_JULIA_BRANCH_DATA_PRESENT", id="branch-data-present"),
        pytest.param("COV001_JULIA_LINE_DATA_MISSING", id="line-data-missing"),
        pytest.param("COV001_JULIA_MISSING_SOURCE_REPORT", id="missing-source-report"),
        pytest.param("COV001_JULIA_NONDETERMINISTIC_PATH", id="nondeterministic-path"),
        pytest.param("COV001_JULIA_UNBOUND_EXCLUSION", id="unbound-exclusion"),
    ),
)
def test_should_fire_existing_native_mutation_when_its_real_adapter_input_is_corrupted(
    tmp_path: Path,
    mutation_id: str,
) -> None:
    # Given: one registered native negative identity
    assert mutation_id in coverage_julia_mutations.MUTATION_IDS
    # When: the mutation uses the actual strict parser/census
    observed = coverage_julia_mutations.execute(tmp_path, mutation_id, tmp_path)
    # Then: every existing selected identity fires, without a new checker
    assert observed == mutation_id


@pytest.mark.parametrize("mapped", (False, True), ids=("compiler-absent", "listed-but-executable"))
def test_should_enforce_path_membership_when_native_julia_mapping_changes(
    tmp_path: Path, mapped: bool
) -> None:
    # Given: a path-only classification followed by changed declaration bytes
    raw, original = coverage_julia_mutations.fixture(tmp_path)
    path = original.production[0].path
    (tmp_path / path).write_bytes(b"function current_declaration end\n")
    (tmp_path / julia.JULIA_NONREPORTABLE_PATH).write_bytes(
        rfc8785.dumps({"files": [{"path": path, "reason": "declaration only"}], "revision": 1})
    )
    census = julia.build_julia_census(tmp_path, (SourceOwnershipEntry("src/julia", "shared"),))
    if not mapped:
        record = f"SF:{path}\nDA:1,1\nLH:1\nLF:1\nend_of_record\n".encode()
        raw = raw.replace(record, f"SF:{path}\nLH:0\nLF:0\nend_of_record\n".encode())
    # When: current native lines are checked against path membership
    # Then: only genuinely empty records may leave the executable denominator
    if mapped:
        with pytest.raises(julia.JuliaExclusionError, match=path) as refusal:
            julia.parse_lcov_report(raw, census, tmp_path)
        assert julia.JULIA_NONREPORTABLE_PATH in str(refusal.value)
    else:
        report = julia.parse_lcov_report(raw, census, tmp_path)
        assert census.nonreportable[0].byte_count == len(b"function current_declaration end\n")
        assert path not in {row.source.path for row in report.files}


def test_should_preserve_bridge_raw_when_a_failed_round_owns_its_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a collected bridge raw and the existing controlled failed-round path
    attempt = tmp_path / "build/coverage/dotnet/failed" / ("1" * 64) / "attempt-00000001"
    attempt.mkdir(parents=True)
    _write(tmp_path, bridge.BRIDGE_RAW_PATH, b"bridge-diagnostic")
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        True,
        journal_started=True,
        prebuild_sha256="2" * 64,
        julia_active=True,
    )
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)
    # When: collection is marked and the same existing lifecycle records failure
    coverage_execution._mark_fresh_collection(state, bridge.BRIDGE_COMMAND_IDS[-1])
    coverage_rust_lifecycle.quarantine_after_failure(state, RuntimeError("fixture"))
    # Then: raw bytes are retained rather than silently reused by a later round
    retained = tuple(
        (tmp_path / "build/coverage/julia-reactant-bridge/failed/orphans").rglob("llvm-cov.json")
    )
    assert len(retained) == 1
    assert retained[0].read_bytes() == b"bridge-diagnostic"
    assert not (tmp_path / bridge.BRIDGE_RAW_PATH).exists()


def test_should_replay_both_raws_when_retained_julia_evidence_is_authenticated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: independently parsed native and LLVM evidence for the current bound source
    raw, census = coverage_julia_mutations.fixture(tmp_path)
    native = julia.parse_lcov_report(raw, census, tmp_path)
    llvm = _bridge_report(tmp_path)
    _write(tmp_path, julia.JULIA_RETAINED_NAME, raw)
    export = coverage_cpp_mutations.export_document(
        tmp_path, ((bridge.BRIDGE_SOURCE, llvm.counts),)
    )
    _write(tmp_path, bridge.BRIDGE_RETAINED_NAME, rfc8785.dumps(cast(Any, export)))
    ownership = tmp_path / "spec/source-ownership.json"
    # These existing parser fixtures supply their already-built censuses; actual
    # registered ownership/designation is exercised by the composed-reader check.
    monkeypatch.setattr(integration, "build_census", lambda _request: census)
    monkeypatch.setattr(
        integration,
        "build_bridge_census",
        lambda _request: bridge.build_census(tmp_path, _OWNERS),
    )
    request = integration.JuliaVerificationInput(tmp_path, None, ownership, _ENGINES, {})
    report = integration.JuliaCollectedReports(
        native, b"", llvm, "executable_lines_and_branches", {}
    )
    # When: an unchanged replay succeeds, then the retained bridge coverage is changed
    integration.replay_retained(tmp_path, request, report)
    changed = coverage_cpp_mutations.export_document(
        tmp_path, ((bridge.BRIDGE_SOURCE, replace(llvm.counts, covered_statements=0)),)
    )
    _write(tmp_path, bridge.BRIDGE_RETAINED_NAME, rfc8785.dumps(cast(Any, changed)))
    with pytest.raises(bindings.CoverageArtifactError, match="retained Julia/bridge"):
        integration.replay_retained(tmp_path, request, report)
    # Then: line/branch projection cannot hide changed authenticated LLVM semantics
    assert (tmp_path / bridge.BRIDGE_RETAINED_NAME).is_file()


@pytest.mark.parametrize(
    "relative,retained_name",
    (
        pytest.param(julia.JULIA_RAW_PATH, julia.JULIA_RETAINED_NAME, id="native-lines"),
        pytest.param(bridge.BRIDGE_RAW_PATH, bridge.BRIDGE_RETAINED_NAME, id="bridge-llvm"),
    ),
)
def test_should_consume_exact_raw_when_julia_collector_is_published(
    tmp_path: Path,
    relative: str,
    retained_name: str,
) -> None:
    # Given: a fresh collector object and its identical published copy.
    _write(tmp_path, relative, b"exact raw")
    retained = tmp_path / "published" / retained_name
    retained.parent.mkdir()
    retained.write_bytes(b"exact raw")
    # When: the existing outer lifecycle consumes that raw after publication.
    coverage_outer._consume_published_raw(tmp_path / relative, retained, "Julia fixture")
    # Then: only the fresh copy is removed, leaving the immutable published payload.
    assert not (tmp_path / relative).exists()
    assert retained.read_bytes() == b"exact raw"


@pytest.mark.parametrize(
    "relative,retained_name",
    (
        pytest.param(julia.JULIA_RAW_PATH, julia.JULIA_RETAINED_NAME, id="native-lines"),
        pytest.param(bridge.BRIDGE_RAW_PATH, bridge.BRIDGE_RETAINED_NAME, id="bridge-llvm"),
    ),
)
def test_should_refuse_changed_raw_when_julia_collector_is_published(
    tmp_path: Path,
    relative: str,
    retained_name: str,
) -> None:
    # Given: a fresh collector object and a changed published payload.
    _write(tmp_path, relative, b"exact raw")
    retained = tmp_path / "published" / retained_name
    retained.parent.mkdir()
    retained.write_bytes(b"changed raw")
    # When: publication attempts to consume evidence with a different identity.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        coverage_outer._consume_published_raw(tmp_path / relative, retained, "Julia fixture")
    # Then: the failure preserves the original diagnostic bytes.
    assert (tmp_path / relative).read_bytes() == b"exact raw"
