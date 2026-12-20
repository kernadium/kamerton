"""Selected Julia executable-line semantics and fail-closed native LCOV controls."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_build import shared_tools
from kamerton_quality import execution_resources
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_environment_hosts,
    coverage_execution,
    coverage_failure,
)
from kamerton_quality.coverage_julia import coverage_julia as julia
from kamerton_quality.coverage_julia import coverage_julia_input
from kamerton_quality.coverage_rust import coverage_rust_lifecycle
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipEntry,
    load_source_ownership,
)

_BASE = julia.JULIA_ROOT
_SHARED = f"{_BASE}/src/shared.jl"
_ENGINE = f"{_BASE}/ext/reactant.jl"
_EMPTY = f"{_BASE}/src/declarations.jl"
_QUALITY = f"{_BASE}/quality.jl"
_COLLECTOR = f"{_BASE}/native_lcov.jl"
_AUDITOR = f"{_BASE}/source_audit.jl"
_LOAD_GUARD = f"{_BASE}/reactant_deprecation_guard.jl"
_TEST = f"{_BASE}/test/contract_tests.jl"
_OWNERS = (
    SourceOwnershipEntry(_BASE, "shared"),
    SourceOwnershipEntry(f"{_BASE}/ext", "engine:julia"),
)
_ORCHESTRATION_SOURCE = {
    "KAMERTON_SOURCE_COMMIT": "a" * 40,
    "KAMERTON_SOURCE_TREE": "b" * 40,
}


def test_should_refuse_stale_source_when_the_native_receipt_retains_an_old_census(
    tmp_path: Path,
) -> None:
    # Given: the exact census collected before a production source changes
    census = _tree(tmp_path)
    _write(tmp_path, _SHARED, b"function control(x)\n    x - 1\nend\n")
    # When: the old native bytes are offered under that identity
    with pytest.raises(julia.JuliaCoverageError, match="bound source changed"):
        julia.parse_lcov_report(_raw(), census, tmp_path)
    # Then: equal line counts cannot conceal changed executable source
    assert census.production


@pytest.mark.parametrize(
    "depot", ("", "relative", ":/missing"), ids=("empty", "relative", "implicit-entry")
)
def test_should_refuse_implicit_depots_when_the_native_child_cannot_be_closed(
    tmp_path: Path, depot: str
) -> None:
    # Given: a host without explicit existing absolute cached depots
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    # When: child activation validates its one caller-provided authenticated root input
    with pytest.raises(coverage_environment.DotnetEnvironmentError):
        coverage_environment.julia_native_child(
            {}, {"PATH": str(tmp_path), "JULIA_DEPOT_PATH": depot}
        )
    # Then: Julia's empty-entry user/system depot expansion cannot be used
    assert host.is_file()


def test_should_launch_the_bound_host_when_a_registered_julia_command_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an activated host/environment, not a PATH-searchable caller substitution
    root = Path(__file__).resolve().parents[4]
    _write(tmp_path, "spec/quality-gates.json", (root / "spec/quality-gates.json").read_bytes())
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        {},
        False,
        julia_active=True,
        julia_host=tmp_path / "bound-julia",
        julia_environment={"JULIA_LOAD_PATH": "@:@stdlib"},
    )
    observed = []

    def complete(argv: tuple[str, ...], **kwargs: object) -> int:
        observed.append((argv, kwargs))
        return 0

    monkeypatch.setattr(coverage_julia_input, "run_forwarded", complete)
    (tmp_path / "cpu").mkdir()
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda root, *, reactant_route="cpu": str(root / reactant_route),
    )
    command = {
        "id": coverage_julia_input.JULIA_NATIVE_COMMAND_IDS[1],
        "argv": ["julia", "--startup-file=no", "fixture.jl"],
        "environment_id": coverage_julia_input.JULIA_ENVIRONMENT_ID,
    }
    # When: the existing outer launch dispatch selects the Julia-owned command
    argv, exit_code = coverage_execution._launch_command(state, command)
    # Then: precompile and receipt argv both use the exact resolved host; receipt stays logical
    assert argv == tuple(command["argv"])
    assert exit_code == 0
    assert state.julia_host is not None
    precompile_and_command = 2
    assert len(observed) == precompile_and_command
    assert observed[0][0][0] == state.julia_host.as_posix()
    assert observed[0][0][-2:] == ("src/julia/Kamerton/quality.jl", "build-cpu")
    assert observed[1][0][0] == state.julia_host.as_posix()
    assert observed[1][1]["env"] == state.julia_environment
    assert observed[1][1]["cwd"] == state.root


@pytest.mark.parametrize(
    "command_id",
    (
        "integrity_check_tests",
        "python_coverage_run",
        "python_harness_coverage_run",
        "python_triton_coverage_run",
    ),
    ids=("integrity", "canonical", "harness", "triton"),
)
def test_should_project_admitted_depots_when_python_children_require_native_julia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str
) -> None:
    # Given: an already admitted Julia child and the unchanged closed Python PATH.
    base = {"PATH": "", "HOME": str(tmp_path)}
    native = {**base, "JULIA_DEPOT_PATH": str(tmp_path / "depot"), "JULIA_LOAD_PATH": "@:@stdlib"}
    state = coverage_execution._RunState(
        tmp_path,
        coverage_execution.default_coverage_paths(tmp_path),
        base,
        False,
        julia_active=True,
        julia_environment=native,
    )
    completed = []
    monkeypatch.setattr(
        coverage_environment_hosts, "triton_c_compiler", lambda _root: Path("/fixture/clang")
    )

    def launch(_argv: tuple[str, ...], **kwargs: object) -> int:
        completed.append(kwargs)
        return 0

    monkeypatch.setattr(execution_resources, "run_forwarded", launch)
    command: dict[str, object] = {"id": command_id, "argv": [".venv/bin/python", "-m", "fixture"]}
    if command_id == "python_triton_coverage_run":
        command["environment_id"] = coverage_environment.PYTHON_TRITON_CHILD_ID
    # When: the existing dispatch launches integrity, canonical, harness or Triton Python children.
    _, exit_code = coverage_execution._launch_command(state, command)
    # Then: both admitted Julia roots survive, but caller PATH remains closed.
    child = cast(dict[str, str], completed[0]["env"])
    assert exit_code == 0 and child["PATH"] == ""
    assert child["JULIA_DEPOT_PATH"] == native["JULIA_DEPOT_PATH"]
    assert child["JULIA_LOAD_PATH"] == "@:@stdlib"
    assert ("TRITON_CACHE_DIR" in child) == (command_id == "python_triton_coverage_run")
    assert ("CC" in child) == (command_id == "python_triton_coverage_run")


def test_should_match_reuse_environment_when_an_ordinary_python_child_requires_julia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a registered Julia engine, closed PATH and explicitly cached depots.
    host = tmp_path / "julia"
    host.write_bytes(b"host")
    host.chmod(0o700)
    depot = tmp_path / "depot"
    depot.mkdir()
    registry = tmp_path / "spec/engines.json"
    registry.parent.mkdir()
    registry.write_text("{}", encoding="utf-8")
    # Julia children read their depots through the shared-depot locator.
    monkeypatch.setattr(shared_tools, "julia_depot_path", lambda _root: str(depot))
    for name, value in _ORCHESTRATION_SOURCE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        coverage_environment_hosts, "load_engine_ids", lambda *_args, **_kwargs: ("julia",)
    )
    monkeypatch.setattr(
        coverage_observations, "_closed_test_environment", lambda *_args, **_kwargs: {"PATH": ""}
    )
    monkeypatch.setattr(
        coverage_environment_hosts, "selected_test_executable", lambda *_args: str(host)
    )
    # When: ordinary execution derives its reuse identity and launch projection.
    argv, child = coverage_observations.ordinary_test_command(
        tmp_path, (".venv/bin/python", "-m", "pytest"), coverage=True
    )
    runner = {**os.environ, "JULIA_DEPOT_PATH": str(depot)}
    _, expected = coverage_environment.julia_native_child({"PATH": ""}, runner, host=host)
    # Then: the same already-admitted projection is used, not a broader environment.
    assert argv == (".venv/bin/python", "-m", "pytest")
    assert child == expected and child["PATH"] == ""


def test_should_preserve_created_julia_raw_when_an_official_round_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: fresh Julia bytes and the existing official failed-round identity

    digest = "1" * 64
    attempt = tmp_path / "build/coverage/dotnet/failed" / digest / "attempt-00000001"
    attempt.mkdir(parents=True)
    raw_path = tmp_path / julia.JULIA_RAW_PATH
    _write(tmp_path, julia.JULIA_RAW_PATH, b"native-lcov-diagnostic")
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
    # When: the existing lifecycle marks collection and quarantines a controlled failure
    coverage_execution._mark_fresh_collection(state, julia.JULIA_COLLECTION_COMMAND_ID)
    coverage_rust_lifecycle.quarantine_after_failure(state, RuntimeError("fixture failure"))
    retained = tuple((tmp_path / "build/coverage/julia/failed/orphans").rglob("coverage.info"))
    # Then: the raw is losslessly retained once and the next collection path is fresh
    assert not raw_path.exists()
    assert len(retained) == 1
    assert retained[0].read_bytes() == b"native-lcov-diagnostic"


def _write(root: Path, path: str, data: bytes) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _tree(root: Path) -> julia.JuliaCoverageCensus:
    for directory in (*julia.JULIA_PRODUCTION_ROOTS, *julia.JULIA_TEST_ROOTS):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for path in (_SHARED, _ENGINE, _QUALITY, _COLLECTOR, _AUDITOR, _LOAD_GUARD, _TEST):
        _write(root, path, b"function control(x)\n    x + 1\nend\n")
    _write(root, _EMPTY, b"function declaration end\n")
    row = {"path": _EMPTY, "reason": "declaration only"}
    _write(
        root,
        julia.JULIA_NONREPORTABLE_PATH,
        rfc8785.dumps(cast(Any, {"files": [row], "revision": 1})),
    )
    return julia.build_julia_census(root, _OWNERS)


def test_should_match_the_published_denominator_when_counting_julia_files() -> None:
    # Given: read the signed root list independently of the collector's own constants.
    root = Path(__file__).resolve().parents[4]
    rule = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["denominator"]["julia"]
    engines = load_engine_ids(root / "spec/engines.json")
    owners = load_source_ownership(root / "spec/source-ownership.json", engines)
    # When: the ordinary collector enumerates the public source and test files.
    census = julia.build_julia_census(root, owners)
    # Then: compare paths, not just counts; neither extra sources nor duplicates can pass.
    for roots, extra, observed in (
        (rule["production_roots"], rule["production_support_files"], census.production),
        (rule["test_roots"], [], census.tests),
    ):
        expected = {
            path.relative_to(root).as_posix()
            for base in roots
            for path in (root / base).rglob("*.jl")
        }
        expected.update(extra)
        assert expected and sorted(file.path for file in observed) == sorted(expected)


@pytest.mark.parametrize(
    "directory", ("src", "ext", "bin", "test"), ids=("sources", "extensions", "launchers", "tests")
)
def test_should_refuse_missing_root_when_native_coverage_census_is_built(
    tmp_path: Path,
    directory: str,
) -> None:
    # Given: the production and test roots of the shipping package.
    _tree(tmp_path)
    missing = tmp_path / julia.JULIA_ROOT / directory
    # When: one complete registered directory is absent.
    missing.rename(missing.with_name("omitted-source"))
    # Then: no measured source or test root can silently disappear.
    with pytest.raises(julia.JuliaMissingSourceError, match="missing Julia root"):
        julia.build_julia_census(tmp_path, _OWNERS)


def test_should_require_new_engine_source_in_the_native_report_even_when_it_has_no_hits(
    tmp_path: Path,
) -> None:
    # Given: an otherwise complete report omits a file in the registered engine extension.
    _tree(tmp_path)
    source_path = f"{julia.JULIA_ROOT}/ext/OpenBLAS/operators.jl"
    _write(tmp_path, source_path, b"compute(x) = x + 1\n")
    census = julia.build_julia_census(tmp_path, _OWNERS)
    # When: the native report lacks that exact leaf.
    with pytest.raises(julia.JuliaMissingSourceError, match="production source"):
        julia.parse_lcov_report(_raw(), census, tmp_path)
    # Then: it belongs to the public engine. A missing record is not evidence of zero hits.
    assert any(
        source.path == source_path and source.owner == "engine:julia"
        for source in census.reportable
    )


def _record(path: str, *, hit: int = 1, empty: bool = False) -> str:
    lines = "" if empty else f"DA:2,{hit}\n"
    return (
        f"SF:{path}\n{lines}LH:{int(not empty and hit > 0)}\nLF:{int(not empty)}\nend_of_record\n"
    )


def _raw(root: Path | None = None) -> bytes:
    records = []
    for path in sorted(
        (_SHARED, _ENGINE, _EMPTY, _QUALITY, _COLLECTOR, _AUDITOR, _LOAD_GUARD, _TEST)
    ):
        rendered = path if root is None else (root / path).as_posix()
        records.append(_record(rendered, empty=path == _EMPTY))
    return "".join(records).encode()


def test_should_project_only_executable_production_lines_when_native_lcov_is_complete(
    tmp_path: Path,
) -> None:
    # Given: measured declaration-only source, ordinary shared/engine lines, and one test file
    census = _tree(tmp_path)
    # When: the native report is parsed and projected through the existing neutral contribution
    report = julia.parse_lcov_report(_raw(), census, tmp_path)
    contribution = julia.project_julia_coverage(report, ("julia",))
    # Then: tests/declarations add no units and absent branches are explicitly not measured
    assert report.counts == CoverageCounts(6, 6, 0, 0)
    assert contribution.engine_counts == {"julia": CoverageCounts(1, 1, 0, 0)}
    assert contribution.include_in_aggregate
    assert julia.JULIA_LINE_LIMITATION["branch_measurement"] == "cannot_reach"
    assert [file.source.path for file in report.files] == sorted(
        (_SHARED, _ENGINE, _QUALITY, _COLLECTOR, _AUDITOR, _LOAD_GUARD)
    )
    assert julia.input_fields(census)["julia_coverage_limitation"] == dict(
        julia.JULIA_LINE_LIMITATION
    )
    fields = cast(dict[str, object], julia.input_fields(census)["julia_coverage_source_census"])
    assert fields["nonreportable"] == {"files": [{"path": _EMPTY}]}


def test_should_retain_equal_semantics_when_only_the_workspace_prefix_changes(
    tmp_path: Path,
) -> None:
    # Given: identical measured rows in the native writer's absolute and portable paths
    census = _tree(tmp_path)
    # When: both reports are parsed under their exact repository root
    relative = julia.parse_lcov_report(_raw(), census, tmp_path)
    absolute = julia.parse_lcov_report(_raw(tmp_path), census, tmp_path)
    # Then: the semantic digest includes the limitation, not local workspace spelling
    assert julia.semantic_lcov_report(relative) == julia.semantic_lcov_report(absolute)


@pytest.mark.parametrize(
    "branch",
    ("BRDA:2,0,0,1", "BRF:0", "BRH:0"),
    ids=("branch-row", "branch-denominator", "branch-covered"),
)
def test_should_refuse_every_branch_record_when_the_selected_native_collector_is_line_only(
    tmp_path: Path, branch: str
) -> None:
    # Given: native line records carrying even an empty branch claim
    census = _tree(tmp_path)
    raw = _raw().replace(b"end_of_record", f"{branch}\nend_of_record".encode(), 1)
    # When: the selected Julia adapter consumes those bytes
    with pytest.raises(julia.JuliaBranchDataError) as refusal:
        julia.parse_lcov_report(raw, census, tmp_path)
    # Then: unsupported branch data never adds units or becomes a passing line report
    assert refusal.value.rule_id == "COV001_JULIA_BRANCH_DATA_PRESENT"


@pytest.mark.parametrize(
    ("before", "after"),
    (
        (b"DA:2,1\n", b""),
        (b"DA:2,1", b"DA:2,-1"),
        (b"DA:2,1", b"DA:0,1"),
        (b"DA:2,1", b"DA:4,1"),
        (b"DA:2,1", b"DA:2,1\nDA:2,1"),
        (b"LH:1", b"LH:0"),
        (b"LF:1", b"LF:2"),
        (b"end_of_record\n", b""),
    ),
    ids=(
        "missing-line",
        "negative-count",
        "zero-line",
        "unbound-line",
        "duplicate-line",
        "covered-mismatch",
        "denominator-mismatch",
        "missing-terminator",
    ),
)
def test_should_refuse_missing_or_contradictory_line_data_when_native_rows_mutate(
    tmp_path: Path, before: bytes, after: bytes
) -> None:
    # Given: one native report with a missing, duplicate, invalid or contradictory line record
    census = _tree(tmp_path)
    raw = _raw().replace(before, after, 1)
    # When: the exact parser evaluates the full report
    with pytest.raises(julia.JuliaCoverageError):
        julia.parse_lcov_report(raw, census, tmp_path)
    # Then: no omission can be projected as line coverage
    assert census.reportable


@pytest.mark.parametrize(
    "path",
    ("../escape.jl", "/other/root/source.jl", "unknown.jl"),
    ids=("parent-escape", "foreign-root", "unknown-source"),
)
def test_should_refuse_unbound_paths_when_a_native_source_identity_is_substituted(
    tmp_path: Path, path: str
) -> None:
    # Given: a report whose engine source is not in the source-bound census
    census = _tree(tmp_path)
    raw = _raw().replace(_ENGINE.encode(), path.encode())
    # When: the repository mapping authenticates every exported source
    with pytest.raises(julia.JuliaPathError):
        julia.parse_lcov_report(raw, census, tmp_path)
    # Then: the bound engine remains unchanged
    assert census.production[0].sha256


def test_should_refuse_a_zero_line_report_when_the_source_is_bound_as_reportable(
    tmp_path: Path,
) -> None:
    # Given: a source with executable lines replaced by an apparently valid LF=0 record
    census = _tree(tmp_path)
    raw = _raw().replace(_record(_ENGINE).encode(), _record(_ENGINE, empty=True).encode())
    # When: the one measured reportability classification is enforced
    with pytest.raises(julia.JuliaCoverageError, match="lacks executable line data") as refusal:
        julia.parse_lcov_report(raw, census, tmp_path)
    # Then: the source cannot turn into a declaration-only exclusion
    assert _ENGINE in {source.path for source in census.reportable}
    assert julia.JULIA_NONREPORTABLE_PATH in str(refusal.value)


def test_should_preserve_missed_engine_lines_when_shared_lines_are_fully_covered(
    tmp_path: Path,
) -> None:
    # Given: one missed engine line and fully covered shared/control lines
    census = _tree(tmp_path)
    raw = _raw().replace(_record(_ENGINE).encode(), _record(_ENGINE, hit=0).encode())
    # When: the same neutral contribution used by COV-001 is projected
    contribution = julia.project_julia_coverage(
        julia.parse_lcov_report(raw, census, tmp_path), ("julia",)
    )
    # Then: engine misses remain in both denominators; no floor is weakened here
    assert contribution.counts == CoverageCounts(5, 6, 0, 0)
    assert contribution.engine_counts["julia"] == CoverageCounts(0, 1, 0, 0)
