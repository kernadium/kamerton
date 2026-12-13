"""Behavior tests for exact COV-001 integer arithmetic and ownership."""

from __future__ import annotations

import json
from pathlib import Path

import kamerton_quality.coverage_core.coverage_artifacts as artifacts
import kamerton_quality.coverage_core.coverage_gate as subject
import kamerton_quality.coverage_dotnet.coverage_dotnet_build as dotnet_build
import pytest
from kamerton_quality.coverage_core import coverage_source
from kamerton_quality.coverage_core.coverage_gate import (
    CANONICAL_REFERENCE_SOURCE_ROOT,
    CensusFile,
    CoverageCounts,
    CoverageError,
    build_census,
)
from kamerton_quality.coverage_dotnet.coverage_dotnet import (
    COVERLET_MSBUILD_VERSION,
    DotnetCoverageCounts,
    DotnetCoverageReport,
    DotnetFileCoverage,
    DotnetSourceFile,
)
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input

from tools.quality.tests.coverage_dotnet.coverage_dotnet_gate_support import (
    _build_receipt,
    _command_arguments,
    _dotnet_execution,
    _dotnet_input_fixture,
)

_COVERED_UNITS = 9
_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    "field",
    [
        "source_commit",
        "source_tree",
        "runtime_sha256",
        "execution_environment_sha256",
        "local_environment_sha256",
    ],
    ids=[
        "source_commit",
        "source_tree",
        "runtime",
        "execution_environment",
        "local",
    ],
)
def test_should_select_a_distinct_generation_when_semantic_execution_context_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: the proposed reuse recipe and explicit fake source/runtime/configuration bindings.
    paths = subject.CoveragePaths(*(tmp_path / str(index) for index in range(7)))
    paths.quality_registry_path.write_text('{"components": [], "shared_component_minimums": {}}')
    context = {
        key: "a" * (40 if key.startswith("source_") else 64)
        for key in coverage_observations._REUSE_CONTEXT_FIELDS
    }
    monkeypatch.setattr(
        subject,
        "load_coverage_decision",
        lambda _paths: {"execution": {"test_reuse": {}}},
    )
    monkeypatch.setattr(subject, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(subject, "build_census", lambda *_args: ((), ()))
    monkeypatch.setattr(subject, "sha256_file", lambda _path: "a" * 64)
    monkeypatch.setattr(coverage_observations, "current_reuse_context", lambda _root: dict(context))
    first, first_digests, *_ = subject.coverage_input(tmp_path, paths)
    context[field] = "b" * len(context[field])
    # When: existing input composition sees a different source/runtime/configuration or local root.
    second, second_digests, *_ = subject.coverage_input(tmp_path, paths)
    # Then: semantic changes select a new immutable generation rather than stripping provenance.
    assert (first == second) == (field == "local_environment_sha256")
    assert (
        first_digests["test_execution_context_sha256"]
        == second_digests["test_execution_context_sha256"]
    ) == (field == "local_environment_sha256")


def test_should_refuse_coverage_input_when_execution_lacks_test_reuse_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a coverage decision whose execution policy omits the required test_reuse object.
    paths = subject.CoveragePaths(*(tmp_path / str(index) for index in range(7)))
    paths.quality_registry_path.write_text('{"components": [], "shared_component_minimums": {}}')
    monkeypatch.setattr(subject, "load_coverage_decision", lambda _paths: {"execution": {}})
    monkeypatch.setattr(subject, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(subject, "build_census", lambda *_args: ((), ()))
    monkeypatch.setattr(subject, "sha256_file", lambda _path: "a" * 64)
    # When: coverage input composition derives execution context bindings.
    with pytest.raises(
        CoverageError,
        match=r"COV001_INVALID_INPUT: decision\.execution\.test_reuse must be an object",
    ) as caught:
        subject.coverage_input(tmp_path, paths)
    # Then: the missing reuse policy is refused rather than silently omitted.
    assert caught.value.rule_id == "COV001_INVALID_INPUT"


def test_should_accept_type_scaffolding_exclusions_when_evaluated(tmp_path: Path) -> None:
    # Given: a Python source containing only valid overload and protocol scaffolding
    source_path = tmp_path / "source.py"
    source_path.write_text(
        "from typing import Protocol, overload\n\n"
        "@overload\n"
        "def convert(value: int) -> int: ...\n\n"
        "class Contract(Protocol):\n"
        "    def identity(self) -> str:\n"
        "        ...\n",
        encoding="utf-8",
    )
    excluded = subject._expected_type_scaffolding_exclusions(source_path)
    summary = {
        "covered_branches": 0,
        "covered_lines": _COVERED_UNITS,
        "excluded_lines": len(excluded),
        "num_branches": 0,
        "num_statements": 10,
    }
    # When: exact exclusions are converted into coverage counts
    counts = subject._coverage_counts(
        {"excluded_lines": list(excluded), "summary": summary}, excluded
    )
    # Then: only the sanctioned scaffolding lines are excluded from the denominator
    assert excluded == (2, 3, 4, 8, 9)
    assert counts.covered_units == _COVERED_UNITS


@pytest.mark.parametrize(
    "content",
    (
        "def runtime_placeholder() -> None:\n    ...\n",
        (
            "from typing import overload\n\n"
            "@overload\n"
            "def convert(value: int) -> int:\n"
            "    return value\n"
        ),
    ),
    ids=("runtime-ellipsis", "real-bodied-overload"),
)
def test_should_reject_exclusion_when_type_scaffolding_shape_is_invalid(
    tmp_path: Path, content: str
) -> None:
    # Given: an ellipsis or overload body that is executable rather than scaffolding
    source_path = tmp_path / "source.py"
    source_path.write_text(content, encoding="utf-8")
    # When: expected type-scaffolding exclusions are resolved
    with pytest.raises(CoverageError, match="COV001_UNBOUND_EXCLUSION"):
        # Then: the invalid exclusion shape is rejected
        subject._expected_type_scaffolding_exclusions(source_path)


def test_should_reject_empty_units_when_denominator_is_zero() -> None:
    # Given: coverage counts with no statement or branch units
    counts = CoverageCounts(0, 0, 0, 0)
    # When: threshold evaluation encounters the empty denominator
    with pytest.raises(CoverageError, match="COV001_EMPTY_DENOMINATOR"):
        # Then: the gate rejects the undefined percentage
        subject.passes_threshold(counts, 9000)


def test_should_reject_empty_canonical_root_when_other_production_exists(tmp_path: Path) -> None:
    # Given: an empty canonical source root beside populated production roots
    roots = (
        CANONICAL_REFERENCE_SOURCE_ROOT,
        "tools/quality/src/kamerton_quality",
        "tools/test-harness/src/kamerton_benchmark",
        "tools/test-harness/src/kamerton_smoke",
    )
    (tmp_path / roots[0]).mkdir(parents=True)
    for root in roots[1:]:
        source_root = tmp_path / root
        source_root.mkdir(parents=True)
        (source_root / "source.py").write_text("value_name = 1\n", encoding="utf-8")
    spec_root = tmp_path / "spec"
    spec_root.mkdir()
    ownership = spec_root / "source-ownership.json"
    ownership.write_text(
        json.dumps(
            {
                "entries": [
                    {"owner": "shared", "path": root}
                    for root in (roots[0], *coverage_rust.RUST_PRODUCTION_ROOTS, *roots[1:])
                ],
                "ownership_model": "longest_prefix",
                "revision": 1,
            }
        ),
        encoding="utf-8",
    )
    (spec_root / "canonical-reference-status.json").write_text("{}", encoding="utf-8")
    decision = {
        "denominator": {
            "non_source_roots": [],
            "python": {"production_roots": list(roots), "test_roots": []},
        }
    }
    # When: the owned source census is built
    with pytest.raises(CoverageError, match="COV001_CANONICAL_REFERENCE_BELOW"):
        # Then: the required canonical-reference denominator is rejected as empty
        build_census(tmp_path, decision, ownership)


def test_should_combine_language_units_when_python_and_dotnet_reports_are_evaluated(
    tmp_path: Path,
) -> None:
    # Given: Python and .NET reports with shared and engine-owned coverage units
    source = tmp_path / "source.py"
    source.write_text("value = 1\n", encoding="utf-8")
    production = (CensusFile("source.py", 10, "a" * 64, "shared"),)
    python_report = {
        "files": {
            "source.py": {
                "excluded_lines": [],
                "summary": {
                    "covered_branches": 0,
                    "covered_lines": 90,
                    "excluded_lines": 0,
                    "num_branches": 0,
                    "num_statements": 100,
                },
            }
        },
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }
    shared = DotnetSourceFile("src/dotnet/Contracts.cs", 1, "b" * 64, "shared")
    engine = DotnetSourceFile("src/dotnet/Engine.cs", 1, "c" * 64, "engine:dotnet_educational")
    dotnet_report = DotnetCoverageReport(
        (
            DotnetFileCoverage(shared, DotnetCoverageCounts(5, 5, 5, 5)),
            DotnetFileCoverage(engine, DotnetCoverageCounts(4, 5, 4, 5)),
        ),
        DotnetCoverageCounts(9, 10, 9, 10),
        COVERLET_MSBUILD_VERSION,
    )
    # When: the cross-language raw report is evaluated
    projection = coverage_source.project_dotnet_coverage(dotnet_report, ("dotnet_educational",))
    result = subject.evaluate_raw_report(
        tmp_path,
        subject.PythonRawReports(python_report, python_report),
        production,
        ("dotnet_educational",),
        (projection,),
    )
    # Then: aggregate counts combine both languages while engine counts remain .NET-owned
    assert result["aggregate"] == {
        "counts": {
            "covered_branches": 9,
            "covered_statements": 99,
            "covered_units": 108,
            "total_branches": 10,
            "total_statements": 110,
            "total_units": 120,
        },
    }
    assert result["engines"] == [
        {
            "counts": {
                "covered_branches": 4,
                "covered_statements": 4,
                "covered_units": 8,
                "total_branches": 5,
                "total_statements": 5,
                "total_units": 10,
            },
            "engine_id": "dotnet_educational",
            "status": "passed",
        }
    ]
    assert result["engine_floor_status"] == "passed"
    assert result["status"] == "passed"


def test_should_replace_single_coverlet_command_when_optimized_engine_is_active() -> None:
    # Given: the active coverage contract and both registered .NET engine identifiers
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    execution = decision["execution"]

    # When: the registration-gated coverage command sequence is activated
    commands = artifacts.active_commands(
        execution,
        ("dotnet_educational", "dotnet_optimized"),
    )
    coverlet_commands = [
        command for command in commands if str(command.get("id", "")).startswith("dotnet_coverlet_")
    ]

    # Then: exactly five ordered collectors form one explicit merge chain
    assert [command["id"] for command in coverlet_commands] == [
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_tensorpack_json",
    ]
    assert all(
        not any("MergeWith=" in argument for argument in _command_arguments(command))
        if index == 0
        else sum("MergeWith=" in argument for argument in _command_arguments(command)) == 1
        for index, command in enumerate(coverlet_commands)
    )
    assert all(command.get("id") != "dotnet_coverlet_json" for command in commands)


def test_should_bind_self_describing_files_when_dotnet_input_is_composed(tmp_path: Path) -> None:
    # Given: the registered .NET projects and self-describing build controls
    census = _dotnet_input_fixture(tmp_path)
    # When: portable prebuild input fields are composed
    fields = artifacts.dotnet_prebuild_input_fields(tmp_path, census, _dotnet_execution())
    # Then: every registered control is bound by ordered path and content identity
    manifest_identity = fields["dotnet_coverage_nonreportable_manifest"]
    assert manifest_identity == {
        "byte_count": 26,
        "path": "spec/coverage/dotnet-nonreportable-files.json",
        "sha256": artifacts.sha256_bytes(b'{"files":[],"revision":1}\n'),
    }
    entries = fields["dotnet_prebuild_files"]
    assert isinstance(entries, tuple)
    paths = [entry["path"] for entry in entries]
    assert paths == sorted(paths)
    assert "Directory.Build.props" in paths
    assert ".editorconfig" in paths
    for target_path in ("src/dotnet/SnapshotProducer.targets", "src/dotnet/TestCoverage.targets"):
        target_bytes = (_REPOSITORY_ROOT / target_path).read_bytes()
        assert next(entry for entry in entries if entry["path"] == target_path) == {
            "byte_count": len(target_bytes),
            "path": target_path,
            "sha256": artifacts.sha256_bytes(target_bytes),
        }
    assert (
        len([path for path in paths if str(path).endswith(".csproj")])
        == artifacts.DOTNET_PROJECT_COUNT
    )
    assert all(set(entry) == {"byte_count", "path", "sha256"} for entry in entries)
    (tmp_path / ".editorconfig").write_text("changed = true\n", encoding="utf-8")
    changed = artifacts.dotnet_prebuild_input_fields(tmp_path, census, _dotnet_execution())
    assert changed != fields
    previous = changed
    for target_path in ("src/dotnet/SnapshotProducer.targets", "src/dotnet/TestCoverage.targets"):
        target_content = (
            f'<Project><Target Name="Changed_{Path(target_path).stem}" /></Project>\n'.encode()
        )
        (tmp_path / target_path).write_bytes(target_content)
        target_changed = artifacts.dotnet_prebuild_input_fields(
            tmp_path, census, _dotnet_execution()
        )
        assert target_changed != previous
        changed_entries = target_changed["dotnet_prebuild_files"]
        assert isinstance(changed_entries, tuple)
        assert next(entry for entry in changed_entries if entry["path"] == target_path) == {
            "byte_count": len(target_content),
            "path": target_path,
            "sha256": artifacts.sha256_bytes(target_content),
        }
        previous = target_changed


def test_should_reject_input_when_unregistered_msbuild_target_is_added(tmp_path: Path) -> None:
    # Given: a .NET input tree containing an unregistered MSBuild targets file
    census = _dotnet_input_fixture(tmp_path)
    (tmp_path / "Directory.Build.targets").write_text("<Project />\n", encoding="utf-8")
    # When: portable prebuild input fields are composed
    with pytest.raises(dotnet_build.DotnetBuildError, match="MSBuild control denominator"):
        # Then: the unregistered build control is rejected
        artifacts.dotnet_prebuild_input_fields(tmp_path, census, _dotnet_execution())


def _current_dotnet_receipt(
    root: Path, prebuild_sha256: str, *, restore: str = "restore"
) -> dict[str, object]:
    for path in dotnet_build.consumed_paths(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"BSJB" if path.suffix == ".pdb" else b"MZ\x90\x00")
    receipt = _build_receipt(
        prebuild_sha256,
        [dict(identity) for identity in dotnet_build.consumed_identities(root)],
        restore=restore,
    )
    dotnet_build.write_build_receipt(root, receipt)
    return receipt


def test_should_bind_final_input_when_current_build_receipt_is_exact(
    tmp_path: Path,
) -> None:
    # Given: exact static inputs and a current receipt bound to real synthetic build files
    census = _dotnet_input_fixture(tmp_path)
    execution = _dotnet_execution()
    static = artifacts.dotnet_prebuild_input_fields(tmp_path, census, execution)
    prebuild_sha256 = artifacts.sha256_bytes(subject.canonical_json_bytes(static))
    receipt = _current_dotnet_receipt(tmp_path, prebuild_sha256)
    # When: final coverage input fields authenticate the on-disk receipt and build files
    fields = artifacts.dotnet_coverage_input_fields(tmp_path, census, execution, {})
    # Then: the portable build receipt is bound into the final input
    assert fields["dotnet_build_receipt"] == dotnet_build.portable_receipt(receipt)


def test_should_reject_current_receipt_when_command_is_not_protected(tmp_path: Path) -> None:
    # Given: a current build receipt containing an unprotected restore command
    census = _dotnet_input_fixture(tmp_path)
    execution = _dotnet_execution()
    static = artifacts.dotnet_prebuild_input_fields(tmp_path, census, execution)
    prebuild_sha256 = artifacts.sha256_bytes(subject.canonical_json_bytes(static))
    _current_dotnet_receipt(tmp_path, prebuild_sha256, restore="forged-restore")
    # When: final coverage input fields authenticate the current receipt
    with pytest.raises(artifacts.CoverageArtifactError, match="command argv differs"):
        # Then: command identity validation rejects the forged receipt
        artifacts.dotnet_coverage_input_fields(tmp_path, census, execution, {})


def test_should_reject_dotnet_command_profile_when_global_packages_query_is_absent() -> None:
    # Given: the live coverage execution with dotnet_global_packages_query removed.
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    execution = dict(decision["execution"])
    execution["dotnet_preparation_commands"] = [
        row
        for row in execution["dotnet_preparation_commands"]
        if row.get("id") != "dotnet_global_packages_query"
    ]
    # When: active .NET commands are resolved for both registered .NET engines.
    with pytest.raises(
        artifacts.CoverageArtifactError,
        match="active \\.NET coverage command denominator differs",
    ):
        # Then: the incomplete preparation profile is refused.
        artifacts.active_commands(execution, ("dotnet_educational", "dotnet_optimized"))


@pytest.mark.parametrize(
    "engine_ids",
    (("dotnet_educational",), ("dotnet_optimized",)),
    ids=("educational-only", "optimized-only"),
)
def test_should_reject_single_dotnet_engine_when_resolving_active_commands(
    engine_ids: tuple[str, ...],
) -> None:
    # Given: the live coverage execution with only one of the two .NET engines registered.
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    # When: active .NET commands are resolved for that single-engine subset.
    with pytest.raises(
        artifacts.DotnetCoverletSequenceError,
        match=r"requires both dotnet_educational and dotnet_optimized",
    ) as caught:
        # Then: one-engine .NET registration hard-fails under COV001_DOTNET_COVERLET_SEQUENCE.
        artifacts.active_commands(decision["execution"], engine_ids)
    assert caught.value.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE"
