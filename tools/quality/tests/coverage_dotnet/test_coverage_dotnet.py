"""Focused behavior tests for the strict COV-001 Coverlet adapter."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest
from kamerton_quality.coverage_dotnet.coverage_dotnet import (
    COVERLET_MSBUILD_VERSION,
    DOTNET_COVERAGE_ADAPTER_VERSION,
    DOTNET_NONREPORTABLE_PATH,
    DOTNET_PRODUCTION_ROOTS,
    DOTNET_TEST_ROOTS,
    DotnetBranchDataMissingError,
    DotnetCoverageCensus,
    DotnetCoverageCounts,
    DotnetMissingSourceReportError,
    DotnetNondeterministicPathError,
    DotnetToolVersionError,
    build_dotnet_census,
    evaluate_coverlet_report,
    load_coverlet_report,
)

from tools.quality.tests.coverage_dotnet.coverage_dotnet_gate_support import (
    coverlet_document,
    coverlet_method,
    create_dotnet_roots,
    write_dotnet_source,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ASSETS_PATH = Path("build/dotnet/obj/Kamerton.Educational.Tests/project.assets.json")
_LOCK_PATH = Path("src/dotnet/Kamerton.Educational.Tests/packages.lock.json")
_NUPKG_PATH = Path("nuget/coverlet.msbuild/10.1.1/coverlet.msbuild.10.1.1.nupkg")


def _installed_coverlet_package() -> Path:
    assets = json.loads((_REPOSITORY_ROOT / _ASSETS_PATH).read_bytes())
    candidates = [
        Path(folder)
        / "coverlet.msbuild"
        / COVERLET_MSBUILD_VERSION
        / f"coverlet.msbuild.{COVERLET_MSBUILD_VERSION}.nupkg"
        for folder in assets["packageFolders"]
    ]
    regular = [path for path in candidates if path.is_file() and not path.is_symlink()]
    assert len(regular) == 1
    return regular[0]


@pytest.fixture(autouse=True)
def _seed_coverlet_toolchain(tmp_path: Path) -> None:
    props = tmp_path / "Directory.Packages.props"
    props.write_bytes((_REPOSITORY_ROOT / props.name).read_bytes())
    lock = tmp_path / _LOCK_PATH
    lock.parent.mkdir(parents=True)
    lock.write_bytes((_REPOSITORY_ROOT / _LOCK_PATH).read_bytes())
    lock_document = json.loads(lock.read_bytes())
    locked = [
        target["coverlet.msbuild"]
        for target in lock_document["dependencies"].values()
        if "coverlet.msbuild" in target
    ]
    assert len(locked) == 1
    nupkg = tmp_path / _NUPKG_PATH
    nupkg.parent.mkdir(parents=True)
    shutil.copyfile(_installed_coverlet_package(), nupkg)
    with zipfile.ZipFile(nupkg) as archive:
        for name in archive.namelist():
            if name.startswith(("build/net10.0/", "buildMultiTargeting/", "tasks/net10.0/")):
                archive.extract(name, nupkg.parent)
    assets = tmp_path / _ASSETS_PATH
    assets.parent.mkdir(parents=True)
    assets.write_text(
        json.dumps(
            {
                "libraries": {
                    f"coverlet.msbuild/{COVERLET_MSBUILD_VERSION}": {
                        "path": f"coverlet.msbuild/{COVERLET_MSBUILD_VERSION}",
                        "sha512": locked[0]["contentHash"],
                        "type": "package",
                    }
                },
                "packageFolders": {f"{tmp_path / 'nuget'}/": {}},
            }
        ),
        encoding="utf-8",
    )


def _complete_fixture(repository_root: Path) -> tuple[DotnetCoverageCensus, dict[str, object]]:
    create_dotnet_roots(repository_root)
    paths = [
        write_dotnet_source(repository_root, root, f"Source{ordinal}.cs")
        for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS)
    ]
    write_dotnet_source(repository_root, DOTNET_TEST_ROOTS[0], "SourceTests.cs")
    census = build_dotnet_census(repository_root)
    report: dict[str, object] = {
        "Kamerton.dll": {f"./{path}": coverlet_document() for path in paths}
    }
    return census, report


def test_should_census_exact_roots_when_regular_csharp_files_exist(tmp_path: Path) -> None:
    # Given: regular production and test C# files across both .NET engines plus a production symlink
    create_dotnet_roots(tmp_path)
    empty_path = write_dotnet_source(tmp_path, "src/dotnet/Kamerton.Contracts", "Empty.cs", "")
    edu_path = write_dotnet_source(tmp_path, "src/dotnet/Kamerton.Educational", "Engine.cs")
    opt_path = write_dotnet_source(tmp_path, "src/dotnet/Kamerton.Optimized", "Runner.cs")
    test_path = write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "EngineTests.cs")
    alias = tmp_path / "src/dotnet/Kamerton.Contracts/Alias.cs"
    alias.symlink_to(tmp_path / edu_path)
    # When: the single two-engine .NET census runs
    census = build_dotnet_census(tmp_path)
    # Then: only regular files appear with deterministic owners and paths across both engines
    assert [source.path for source in census.production] == [empty_path, edu_path, opt_path]
    assert [source.owner for source in census.production] == [
        "shared",
        "engine:dotnet_educational",
        "engine:dotnet_optimized",
    ]
    assert census.production[0].byte_count == 0
    assert [source.path for source in census.tests] == [test_path]
    assert census.reportable == census.production
    assert census.nonreportable == ()


def test_should_aggregate_integer_hits_when_report_is_complete(tmp_path: Path) -> None:
    # Given: a complete Coverlet report with mixed line and branch hit counts
    create_dotnet_roots(tmp_path)
    paths = [
        write_dotnet_source(tmp_path, root, f"Source{ordinal}.cs")
        for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS)
    ]
    write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "SourceTests.cs")
    census = build_dotnet_census(tmp_path)
    report = {
        "Contracts.dll": {
            f"./{paths[0]}": coverlet_document(
                coverlet_method(
                    {"10": 0, "11": 2},
                    [{"Hits": 0}, {"Hits": 3}],
                )
            )
        },
        "Educational.dll": {
            paths[1]: coverlet_document(coverlet_method({"20": 4}, [])),
            **{f"./{path}": coverlet_document(coverlet_method({}, [])) for path in paths[2:]},
        },
    }
    # When: the report is evaluated against the production census
    result = evaluate_coverlet_report(
        tmp_path,
        report,
        census.production,
    )
    # Then: statement and branch totals aggregate across every source file
    assert result.counts == DotnetCoverageCounts(2, 3, 1, 2)
    assert [file.source.path for file in result.files] == sorted(paths)


@pytest.mark.parametrize(
    "raw_path",
    (
        "/workspace/src/dotnet/Source.cs",
        "../src/dotnet/Source.cs",
        "src\\dotnet\\Source.cs",
        "src/dotnet//Source.cs",
    ),
    ids=("absolute", "parent-relative", "backslash", "noncanonical"),
)
def test_should_reject_path_when_report_is_not_pathmapped(tmp_path: Path, raw_path: str) -> None:
    # Given: a complete report whose first source path is made nondeterministic
    census, report = _complete_fixture(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    first_path = next(iter(module))
    module[raw_path] = module.pop(first_path)
    # When: the mutated report is evaluated
    with pytest.raises(DotnetNondeterministicPathError):
        # Then: the adapter rejects the non-pathmapped source path
        evaluate_coverlet_report(
            tmp_path,
            report,
            census.production,
        )


def test_should_normalize_document_when_absolute_path_is_under_authenticated_root(
    tmp_path: Path,
) -> None:
    # Given: Coverlet's native JSON spelling one source under the canonical checkout root
    census, report = _complete_fixture(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    first_path = next(iter(module))
    relative = first_path.removeprefix("./")
    absolute = (tmp_path / relative).resolve(strict=True).as_posix()
    module[absolute] = module.pop(first_path)
    # When: the report is evaluated in a relocated checkout
    result = evaluate_coverlet_report(tmp_path, report, census.reportable)
    # Then: only the authenticated root prefix is removed
    assert [item.source.path for item in result.files] == sorted(
        source.path for source in census.reportable
    )


def test_should_reject_duplicate_when_paths_normalize_to_same_document(tmp_path: Path) -> None:
    # Given: a complete report containing two spellings of one source path
    census, report = _complete_fixture(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    first_path = next(iter(module))
    module[first_path.removeprefix("./")] = module[first_path]
    # When: the duplicate-path report is evaluated
    with pytest.raises(DotnetNondeterministicPathError, match="duplicate document"):
        # Then: the adapter rejects the normalized duplicate document
        evaluate_coverlet_report(
            tmp_path,
            report,
            census.production,
        )


@pytest.mark.parametrize("mutation", ("missing", "extra"), ids=("missing", "extra"))
def test_should_reject_report_when_source_file_set_differs(tmp_path: Path, mutation: str) -> None:
    # Given: a complete report with a missing or unexpected source document
    census, report = _complete_fixture(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    if mutation == "missing":
        module.pop(next(iter(module)))
    else:
        module["./src/dotnet/Unexpected.cs"] = coverlet_document()
    # When: the mismatched report is evaluated
    with pytest.raises(DotnetMissingSourceReportError, match="report mismatch") as refusal:
        # Then: the adapter rejects the changed source-file set
        evaluate_coverlet_report(
            tmp_path,
            report,
            census.production,
        )
    assert DOTNET_NONREPORTABLE_PATH in str(refusal.value)


@pytest.mark.parametrize("mapped", (False, True), ids=("compiler-absent", "listed-but-executable"))
def test_should_enforce_path_membership_when_coverlet_reports_current_sources(
    tmp_path: Path, mapped: bool
) -> None:
    # Given: path-only membership and a source edit with no static digest refresh
    original, report = _complete_fixture(tmp_path)
    path = original.production[0].path
    (tmp_path / DOTNET_NONREPORTABLE_PATH).write_text(
        json.dumps(
            {"files": [{"path": path}], "revision": 1}, separators=(",", ":"), sort_keys=True
        )
        + "\n"
    )
    (tmp_path / path).write_text("interface CurrentDeclaration {}\n")
    census = build_dotnet_census(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    if not mapped:
        module.pop(f"./{path}")
    # When: actual Coverlet mapping is compared against path membership
    # Then: only genuinely absent paths may leave the executable denominator
    if mapped:
        with pytest.raises(DotnetMissingSourceReportError, match=path) as refusal:
            evaluate_coverlet_report(tmp_path, report, census.reportable)
        # A listed executable path fails and names the manifest to correct.
        assert DOTNET_NONREPORTABLE_PATH in str(refusal.value)
    else:
        actual = evaluate_coverlet_report(tmp_path, report, census.reportable)
        # A compiler-absent path stays in the current full source census.
        assert census.nonreportable[0].byte_count == len("interface CurrentDeclaration {}\n")
        assert path not in {row.source.path for row in actual.files}


@pytest.mark.parametrize(
    "method",
    (
        {"Lines": {"10": 1}},
        {"Branches": []},
        coverlet_method({"10": True}, []),
        coverlet_method({"10": 1}, [{"Hits": "1"}]),
    ),
    ids=("branches-missing", "lines-missing", "line-hits", "branch-hits"),
)
def test_should_reject_report_when_count_data_is_missing_or_noninteger(
    tmp_path: Path, method: dict[str, object]
) -> None:
    # Given: a complete report with missing or noninteger coverage counts
    census, report = _complete_fixture(tmp_path)
    module = report["Kamerton.dll"]
    assert isinstance(module, dict)
    first_path = next(iter(module))
    module[first_path] = coverlet_document(method)
    # When: the malformed count data is evaluated
    with pytest.raises(DotnetBranchDataMissingError):
        # Then: the adapter rejects incomplete branch or line evidence
        evaluate_coverlet_report(
            tmp_path,
            report,
            census.production,
        )


@pytest.mark.parametrize(
    "mutation",
    ("pin", "lock", "nupkg", "extracted-task"),
    ids=("central-pin", "lock-record", "artifact-bytes", "extracted-task-bytes"),
)
def test_should_reject_report_when_coverlet_toolchain_differs(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a complete report and one mutated Coverlet toolchain component
    census, report = _complete_fixture(tmp_path)
    if mutation == "pin":
        path = tmp_path / "Directory.Packages.props"
        path.write_bytes(path.read_bytes().replace(b'Version="10.1.1"', b'Version="10.0.0"'))
    elif mutation == "lock":
        path = tmp_path / _LOCK_PATH
        path.write_bytes(
            path.read_bytes().replace(b'"resolved": "10.1.1"', b'"resolved": "10.0.0"', 1)
        )
    elif mutation == "nupkg":
        path = tmp_path / _NUPKG_PATH
        path.write_bytes(path.read_bytes() + b"forged")
    else:
        path = tmp_path / "nuget/coverlet.msbuild/10.1.1/tasks/net10.0/coverlet.msbuild.tasks.dll"
        path.write_bytes(path.read_bytes() + b"forged")
    # When: the report is evaluated with the altered toolchain
    with pytest.raises(DotnetToolVersionError, match="COV001_DOTNET_TOOL_VERSION"):
        # Then: toolchain identity validation rejects the mutation
        evaluate_coverlet_report(
            tmp_path,
            report,
            census.production,
        )


def test_should_reject_json_when_duplicate_member_would_change_denominator(tmp_path: Path) -> None:
    # Given: a Coverlet document with duplicate JSON members for one source
    census, _report = _complete_fixture(tmp_path)
    first_source = census.production[0].path
    report_path = tmp_path / "coverlet.json"
    report_path.write_text(
        '{"module":{"./' + first_source + '":{},"./' + first_source + '":{}}}',
        encoding="utf-8",
    )
    # When: the raw coverage report is loaded
    with pytest.raises(DotnetBranchDataMissingError, match="duplicate JSON member"):
        # Then: duplicate-member detection rejects the ambiguous denominator
        load_coverlet_report(
            tmp_path,
            report_path,
            census.production,
        )


def test_should_load_exact_bytes_when_report_is_valid(tmp_path: Path) -> None:
    # Given: a valid serialized Coverlet report and matching production census
    census, report = _complete_fixture(tmp_path)
    report_path = tmp_path / "coverlet.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    # When: the report is loaded and normalized
    raw_bytes, normalized = load_coverlet_report(
        tmp_path,
        report_path,
        census.production,
    )
    # Then: exact bytes, adapter metadata, and normalized coverage counts are preserved
    assert raw_bytes == report_path.read_bytes()
    assert normalized.adapter_version == DOTNET_COVERAGE_ADAPTER_VERSION
    assert normalized.counts.total_statements == len(DOTNET_PRODUCTION_ROOTS)
