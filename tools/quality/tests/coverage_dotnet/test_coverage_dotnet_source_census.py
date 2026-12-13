"""Source-census and exclusion tests for the strict COV-001 Coverlet adapter."""

from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_dotnet.coverage_dotnet import (
    DOTNET_NONREPORTABLE_PATH,
    DOTNET_PRODUCTION_ROOTS,
    DOTNET_TEST_ROOTS,
    DotnetMissingSourceReportError,
    DotnetUnboundExclusionError,
    build_dotnet_census,
    require_cov_ownership,
)

from tools.quality.tests.coverage_dotnet.coverage_dotnet_gate_support import (
    create_dotnet_roots,
    write_dotnet_source,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_DOTNET_PRODUCTION_ROOT_COUNT = 12
_DOTNET_TEST_ROOT_COUNT = 6
_DOTNET_RESTORE_FILES_PER_PROJECT = 5


def _write_nonreportable_manifest(repository_root: Path, paths: list[str]) -> None:
    rows = [{"path": relative, "reason": "declaration only"} for relative in paths]
    document = {"files": sorted(rows, key=lambda row: str(row["path"])), "revision": 1}
    (repository_root / DOTNET_NONREPORTABLE_PATH).write_text(
        json.dumps(document, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_exclusion_text_is_ignored(repository_root: Path, content: str) -> None:
    create_dotnet_roots(repository_root)
    for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS):
        write_dotnet_source(repository_root, root, f"Source{ordinal}.cs", content)
    write_dotnet_source(repository_root, DOTNET_TEST_ROOTS[0], "Tests.cs")
    census = build_dotnet_census(repository_root)
    assert len(census.production) == len(DOTNET_PRODUCTION_ROOTS)


def test_should_omit_only_listed_nonreportable_path_when_current_source_changes(
    tmp_path: Path,
) -> None:
    # Given: one declaration-only path, then a current source edit without a manifest refresh
    create_dotnet_roots(tmp_path)
    paths = [
        write_dotnet_source(tmp_path, root, f"Source{ordinal}.cs")
        for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS)
    ]
    write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "SourceTests.cs")
    _write_nonreportable_manifest(tmp_path, [paths[0]])
    (tmp_path / paths[0]).write_text("interface CurrentDeclaration {}\n")
    # When: the complete and executable censuses are constructed
    census = build_dotnet_census(tmp_path)
    # Then: the file remains in the full census and only leaves the reportable projection
    assert [source.path for source in census.production] == paths
    assert [source.path for source in census.nonreportable] == [paths[0]]
    assert [source.path for source in census.reportable] == paths[1:]
    assert census.nonreportable[0].byte_count == len("interface CurrentDeclaration {}\n")


def test_should_bind_complete_two_engine_profile_when_single_dotnet_census_runs() -> None:
    # Given: the live two-engine .NET source, decision roots and package layout
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    dotnet = decision["denominator"]["csharp_dotnet"]
    # When: the single .NET census and build paths are resolved without a profile switch
    census = build_dotnet_census(_REPOSITORY_ROOT)
    projects = coverage_dotnet_build.project_names()
    restore = coverage_dotnet_build.restore_paths(Path())
    consumed = coverage_dotnet_build.consumed_paths(Path())

    # Then: twelve production roots, six test-source roots and seventeen projects are bound.
    assert len(DOTNET_PRODUCTION_ROOTS) == _DOTNET_PRODUCTION_ROOT_COUNT
    assert len(DOTNET_TEST_ROOTS) == _DOTNET_TEST_ROOT_COUNT
    assert list(DOTNET_PRODUCTION_ROOTS) == dotnet["production_roots"]
    assert list(DOTNET_TEST_ROOTS) == dotnet["test_roots"]
    assert dotnet["ownership"] == coverage_dotnet._OWNERS
    require_cov_ownership(decision)
    assert all(
        any(source.path.startswith(f"{root}/") for source in census.production)
        for root in DOTNET_PRODUCTION_ROOTS
    )
    assert all(
        any(source.path.startswith(f"{root}/") for source in census.tests)
        for root in DOTNET_TEST_ROOTS
    )
    assert len(projects) == coverage_artifacts.DOTNET_PROJECT_COUNT
    layout = json.loads(
        (_REPOSITORY_ROOT / "spec/dotnet-package-layout.json").read_text(encoding="utf-8")
    )
    auxiliary_projects = {Path(row["path"]).stem for row in layout.get("auxiliary_projects", ())}
    assert auxiliary_projects.isdisjoint(projects)
    solution = ET.parse(_REPOSITORY_ROOT / "src/dotnet/Kamerton.slnx")
    actual_projects = {Path(element.attrib["Path"]).stem for element in solution.iter("Project")}
    assert set(projects) | auxiliary_projects == actual_projects
    assert len(restore) == len(projects) * _DOTNET_RESTORE_FILES_PER_PROJECT
    assert len(consumed) == coverage_artifacts.DOTNET_ARTIFACT_COUNT


def test_should_refuse_drifted_dotnet_ownership_when_cov_decision_differs() -> None:
    # Given: a copy of COV-001 whose csharp_dotnet.ownership drifts for one root
    decision = copy.deepcopy(
        json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    )
    decision["denominator"]["csharp_dotnet"]["ownership"]["src/dotnet/Kamerton.Optimized"] = (
        "shared"
    )

    # When: require_cov_ownership binds the collector ownership map against COV-001
    with pytest.raises(DotnetMissingSourceReportError, match=r"COV \.NET ownership") as caught:
        require_cov_ownership(decision)

    # Then: ownership drift fails closed under the missing-source rule
    assert caught.value.rule_id == "COV001_DOTNET_MISSING_SOURCE_REPORT"


@pytest.mark.parametrize(
    "helper",
    (
        pytest.param(
            "src/dotnet/Kamerton.TestSupport/CompletedReset/CompletedResetSliceDigestKat.cs",
            id="shared-reset-known-answer",
        ),
        pytest.param(
            "src/dotnet/Kamerton.TestSupport/Initialization/InitializationPublicationAssertions.cs",
            id="shared-initialization-publication",
        ),
    ),
)
def test_should_classify_shared_helper_as_test_when_source_roots_exceed_project_roots(
    helper: str,
) -> None:
    # Given: a linked test-only helper consumed by both existing engine test projects.
    # When: the live complete census and independent project roster are resolved.
    census = build_dotnet_census(_REPOSITORY_ROOT)
    projects = coverage_dotnet_build.project_names()
    # Then: the helper remains test source without becoming a production file or a project.
    assert [source.owner for source in census.tests if source.path == helper] == ["test"]
    assert helper not in {source.path for source in census.production}
    assert "Kamerton.TestSupport" not in projects
    assert len(projects) == coverage_artifacts.DOTNET_PROJECT_COUNT


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param(None, id="accepted-current-roster"),
        pytest.param("missing", id="missing-project"),
        pytest.param("duplicate", id="duplicate-project"),
        pytest.param("wrong-path", id="foreign-project-path"),
        pytest.param("source-only-root", id="test-source-is-not-project"),
    ),
)
def test_should_require_exact_closed_roster_when_build_layout_is_loaded(
    tmp_path: Path, mutation: str | None
) -> None:
    # Given: the current project roster and one adjacent denominator substitution, if selected.
    projects = coverage_dotnet_build.project_names()
    paths = [f"src/dotnet/{name}/{name}.csproj" for name in projects]
    if mutation == "missing":
        paths.pop()
    elif mutation == "duplicate":
        paths[-1] = paths[0]
    elif mutation == "wrong-path":
        paths[-1] = "src/dotnet/Unknown/Unknown.csproj"
    elif mutation == "source-only-root":
        paths.append("src/dotnet/Kamerton.TestSupport/Kamerton.TestSupport.csproj")
    layout = tmp_path / "spec/dotnet-package-layout.json"
    layout.parent.mkdir()
    layout.write_text(
        json.dumps(
            {
                "projects": [{"path": path} for path in paths],
                "solution_path": "src/dotnet/Kamerton.slnx",
            }
        )
    )

    # When: the existing build binder resolves the declared package layout.
    def load_layout() -> tuple[Path, tuple[Path, ...]]:
        return coverage_dotnet_build._layout(tmp_path)

    # Then: only the exact complete roster is accepted, not merely a matching configured count.
    if mutation is None:
        _layout, observed = load_layout()
        assert tuple(path.stem for path in observed) == projects
    else:
        with pytest.raises(
            coverage_dotnet_build.DotnetBuildError, match="project denominator differs"
        ):
            load_layout()


@pytest.mark.parametrize(
    "mutation",
    ("unknown-path", "unknown-field", "duplicate", "noncanonical"),
    ids=("unknown-path", "unknown-field", "duplicate", "noncanonical"),
)
def test_should_reject_census_when_nonreportable_manifest_is_invalid(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a nonreportable manifest with one adjacent integrity or canonicality defect
    create_dotnet_roots(tmp_path)
    paths = [
        write_dotnet_source(tmp_path, root, f"Source{ordinal}.cs")
        for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS)
    ]
    write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "SourceTests.cs")
    _write_nonreportable_manifest(tmp_path, [paths[0]])
    manifest = tmp_path / DOTNET_NONREPORTABLE_PATH
    document = json.loads(manifest.read_bytes())
    if mutation == "unknown-path":
        document["files"][0]["path"] = "src/dotnet/Missing.cs"
    elif mutation == "unknown-field":
        document["unexpected"] = True
    elif mutation == "duplicate":
        document["files"].append(dict(document["files"][0]))
    else:
        manifest.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if mutation != "noncanonical":
        manifest.write_text(
            json.dumps(document, separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
    # When: the complete .NET source census is built
    with pytest.raises(DotnetUnboundExclusionError, match="COV001_DOTNET_UNBOUND_EXCLUSION"):
        # Then: no forged or noncanonical omission enters the executable denominator
        build_dotnet_census(tmp_path)


@pytest.mark.parametrize(
    "content",
    (
        "using System.Diagnostics.CodeAnalysis;\n[ExcludeFromCodeCoverage]\nclass Source {}\n",
        'using System.CodeDom.Compiler;\n[GeneratedCode("tool", "1")]\nclass Source {}\n',
        '[System.CodeDom.Compiler.GeneratedCodeAttribute("tool", "1")]\nclass Source {}\n',
        "#line hidden\nclass Source {}\n",
        "#   line   hidden sentinel\nclass Source {}\n",
    ),
    ids=(
        "coverage-attribute",
        "generated-code-short-attribute",
        "generated-code-full-attribute",
        "line-directive",
        "spaced-line-directive",
    ),
)
def test_should_reject_source_when_unbound_exclusion_is_present(
    tmp_path: Path, content: str
) -> None:
    # Given: registered C# roots containing an executable exclusion construct
    create_dotnet_roots(tmp_path)
    for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS):
        write_dotnet_source(
            tmp_path, root, f"Source{ordinal}.cs", content if ordinal == 0 else "class X {}\n"
        )
    write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "Tests.cs")
    # When: the production source census is built
    with pytest.raises(DotnetUnboundExclusionError, match="COV001_DOTNET_UNBOUND_EXCLUSION"):
        # Then: the census rejects the unbound coverage exclusion
        build_dotnet_census(tmp_path)


@pytest.mark.parametrize(
    "content",
    (
        '// [ExcludeFromCodeCoverage]\nclass Source { string Text = "#line hidden"; }\n',
        'class Source { const string Text = """\n#line hidden\n"""; }\n',
    ),
    ids=("comment-and-ordinary-literal", "multiline-raw-literal"),
)
def test_should_ignore_exclusion_text_when_it_is_not_executable_source(
    tmp_path: Path, content: str
) -> None:
    # Given: exclusion-like text contained in a comment or string literal
    # When: the production census scans the exclusion-like text
    # Then: it does not affect the production census
    _assert_exclusion_text_is_ignored(tmp_path, content)


def test_should_reject_directive_when_adversarial_raw_literal_precedes_it(tmp_path: Path) -> None:
    # Given: a raw literal followed by an executable hidden-line directive
    create_dotnet_roots(tmp_path)
    content = 'class Source { const string Text = """\n"\n"""; }\n#line hidden\n'
    for ordinal, root in enumerate(DOTNET_PRODUCTION_ROOTS):
        write_dotnet_source(
            tmp_path, root, f"Source{ordinal}.cs", content if ordinal == 0 else "class X {}\n"
        )
    write_dotnet_source(tmp_path, DOTNET_TEST_ROOTS[0], "Tests.cs")
    # When: the production source census is built
    with pytest.raises(DotnetUnboundExclusionError, match="COV001_DOTNET_UNBOUND_EXCLUSION"):
        # Then: the executable directive is rejected as an unbound exclusion
        build_dotnet_census(tmp_path)


def test_should_ignore_attribute_text_when_it_occurs_only_in_directives(tmp_path: Path) -> None:
    # Given: a source filename and region label containing attribute-like text, not attributes.
    content = (
        '#line 1 "ExcludeFromCodeCoverage.cs"\n'
        "#region GeneratedCode note\nclass Source {}\n#endregion\n"
    )
    # When: the two lexical views distinguish actual hidden-line directives from attributes.
    # Then: directive text cannot be mistaken for an executable coverage exclusion.
    _assert_exclusion_text_is_ignored(tmp_path, content)
