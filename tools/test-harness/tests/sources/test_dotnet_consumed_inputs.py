"""Source-only controls for the actual SDK read set and original Git metadata replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from benchmark_source_support import _git_executable
from kamerton_benchmark.compiler_inputs.dotnet_source_inputs import dotnet_solution_inputs
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.runtime import source_binding
from kamerton_benchmark.runtime.interpreted_runtime import runtime_query_argv
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_smoke.source_inputs import input_tree_file, input_tree_paths, verified_input_tree

from sources.test_source_input_tree import _git, source_repository

__all__ = ["source_repository"]

_ENGINE = "dotnet_educational"
_SOLUTION = "src/dotnet/Fixture.slnx"
_PROJECT = "src/dotnet/Runner/Runner.csproj"
_VERSION = "src/dotnet/Runner/consumed_versions.json"
_LAYOUT = "spec/dotnet-package-layout.json"
_VERSIONS: JsonObject = {
    "spec_versions": {"numerics": "fixture_numerics_v1"},
    "file_format_versions": {"snapshot": "fixture_snapshot_v2"},
    "protocol_versions": {"request": "fixture_request_v1"},
}


@pytest.fixture
def dotnet_repository(source_repository: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # This fixture authors its own selectors/data; explicit placement tests select their own root.
    monkeypatch.delenv("KAMERTON_ANSWERS_ROOT", raising=False)
    root = source_repository
    build = [
        "dotnet",
        "build",
        _PROJECT,
        "--configuration",
        "Release",
        "--nologo",
        "-p:ContinuousIntegrationBuild=true",
        "-p:Deterministic=true",
        "-p:RunAnalyzers=true",
        "-p:TreatWarningsAsErrors=true",
        "-p:UseSharedCompilation=false",
        "-nodeReuse:false",
        "--no-restore",
    ]
    files = {
        _SOLUTION: '<Solution><Project Path="Runner/Runner.csproj" /></Solution>',
        _PROJECT: '<Project Sdk="Microsoft.NET.Sdk"><ItemGroup>'
        '<ProjectReference Include="../Library/Library.csproj" />'
        '<Compile Include="../Shared/Linked.cs" />'
        '<EmbeddedResource Include="consumed_versions.json" />'
        '<EmbeddedResource Include="../../../evidence/fixture.bin" />'
        "</ItemGroup></Project>",
        "src/dotnet/Library/Library.csproj": '<Project Sdk="Microsoft.NET.Sdk" />',
        "src/dotnet/Runner/Program.cs": "class Program {}",
        "src/dotnet/Library/Library.cs": "class Library {}",
        "src/dotnet/Shared/Linked.cs": "class Linked {}",
        "src/dotnet/Runner/packages.lock.json": "{}",
        "src/dotnet/Library/packages.lock.json": "{}",
        "evidence/fixture.bin": "retained executable fixture",
        ".editorconfig": "root = true",
        "Directory.Build.props": "<Project />",
        "Directory.Packages.props": "<Project />",
        "global.json": "{}",
        _VERSION: json.dumps(_VERSIONS, sort_keys=True, separators=(",", ":")),
        _LAYOUT: json.dumps(
            {
                "consumed_inputs": {
                    _ENGINE: {
                        "dotnet_projects": [_PROJECT],
                        "versions_path": _VERSION,
                        "version_keys": {
                            "spec_versions": ["numerics"],
                            "file_format_versions": ["snapshot"],
                            "protocol_versions": ["request"],
                        },
                    }
                }
            }
        ),
        "spec/quality-gates.json": json.dumps(
            {
                "components": [
                    {"component_id": _ENGINE, "path": "src/dotnet", "gates": {"build": [build]}}
                ]
            }
        ),
    }
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture actual solution build")
    return root


def test_should_bind_exact_solution_inputs_when_projects_link_sources_and_embed_fixtures(
    dotnet_repository: Path,
) -> None:
    # Given: one solution project references a library and links external source and fixtures.
    root = dotnet_repository
    # When: the existing declared build is inspected without invoking any compiler or runtime.
    binding = source_binding.capture_source_binding(root, _ENGINE)
    paths = cast(list[str], binding["source_input_paths"])
    # Then: actual references are included; unrelated tracked source and documents are not.
    assert "src/dotnet/Library/Library.cs" in paths
    assert "src/dotnet/Shared/Linked.cs" in paths
    assert "evidence/fixture.bin" in paths and _VERSION in paths
    assert "src/program.py" not in paths
    assert binding["spec_versions"] == _VERSIONS["spec_versions"]


def test_should_replay_original_project_graph_when_later_commits_change_build_metadata(
    dotnet_repository: Path,
) -> None:
    # Given: an original result retains its exact project and semantic-version Git objects.
    root = dotnet_repository
    original = source_binding.capture_source_binding(root, _ENGINE)
    # When: a successor changes both the project graph and semantic meaning.
    (root / _PROJECT).write_text('<Project Sdk="Microsoft.NET.Sdk" />')
    (root / _VERSION).write_text(
        json.dumps({**_VERSIONS, "spec_versions": {"numerics": "fixture_v2"}})
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture later incompatible project graph")
    source_binding.verify_source_binding(root, root / "not-a-source-checkout", _ENGINE, original)
    # Then: original metadata, not the present filesystem or caller directory, governs replay.
    assert (
        input_tree_file(root, str(original["source_tree"]), _VERSION)
        == json.dumps(_VERSIONS, sort_keys=True, separators=(",", ":")).encode()
    )
    assert "evidence/fixture.bin" in input_tree_paths(root, str(original["source_tree"]))


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("import", id="unresolved-import"),
        pytest.param("compile-removal", id="explicit-compile-removal"),
        pytest.param("wildcard", id="unresolved-resource-wildcard"),
        pytest.param("external-item", id="source-root-escape"),
        pytest.param("build-command", id="foreign-build-command"),
    ],
)
def test_should_refuse_an_unresolved_read_set_when_build_metadata_exceeds_the_supported_graph(
    dotnet_repository: Path,
    fault: str,
) -> None:
    # Given: the supported source-owned solution build has an explicit exact read set.
    root = dotnet_repository
    # When: new metadata introduces a source dependency the provider cannot authenticate.
    changes = {
        "import": '<Import Project="other.props" />',
        "compile-removal": '<ItemGroup><Compile Remove="Program.cs" /></ItemGroup>',
        "wildcard": '<ItemGroup><EmbeddedResource Include="*.bin" /></ItemGroup>',
        "external-item": '<ItemGroup><EmbeddedResource Include="../../../../absent" /></ItemGroup>',
    }
    if fault == "build-command":
        registry = json.loads((root / "spec/quality-gates.json").read_text())
        registry["components"][0]["gates"]["build"] = [["/bin/true"]]
        (root / "spec/quality-gates.json").write_text(json.dumps(registry))
    else:
        (root / _PROJECT).write_text("<Project>" + changes[fault] + "</Project>")
    # Then: no approximate census or optimized-command claim substitutes for the missing read set.
    with pytest.raises(BenchmarkError, match=r"input|build|compile|expression"):
        source_binding.declared_source_inputs(root, _ENGINE)


def test_should_materialize_exact_projected_tree_when_no_custom_source_ref_is_created(
    dotnet_repository: Path,
) -> None:
    # Given: a consumed-input projection is not the whole commit tree.
    root = dotnet_repository
    paths = dotnet_solution_inputs(root, _SOLUTION)
    result = verified_input_tree(root, paths)
    # When: the exact subset is materialized for the protected runtime source carrier.
    # Then: names and bytes replay, without creating a custom source-history retention ref.
    assert _git(root, "for-each-ref", "--format=%(refname)", "refs/kamerton/source-inputs/") == ""
    assert input_tree_file(root, result.tree, _PROJECT) == (root / _PROJECT).read_bytes()
    assert input_tree_paths(root, result.tree) == paths


@pytest.mark.parametrize(
    "claim",
    [
        pytest.param(None, id="no-caller-source-claim"),
        pytest.param("matching", id="matching-verified-tree"),
        pytest.param("foreign-tree", id="conflicting-tree-claim"),
        pytest.param("private-commit", id="private-commit-claim"),
    ],
)
def test_should_bind_existing_source_transport_when_only_verified_identity_is_available(
    claim: str | None,
) -> None:
    # Given: verified consumed source has no independently designated public commit.
    binding: JsonObject = {"source_tree": "a" * 40, "source_commit": None}
    environment = {"LC_ALL": "C.UTF-8"}
    if claim == "matching":
        environment["KAMERTON_SOURCE_TREE"] = "a" * 40
    elif claim == "foreign-tree":
        environment["KAMERTON_SOURCE_TREE"] = "b" * 40
    elif claim == "private-commit":
        environment["KAMERTON_SOURCE_COMMIT"] = "c" * 40
    # When: the existing launch transport is bound, not trusted as identity evidence.
    if claim in {"foreign-tree", "private-commit"}:
        with pytest.raises(BenchmarkError, match="caller source claim"):
            source_binding.bound_source_environment(environment, binding)
    else:
        actual = source_binding.bound_source_environment(environment, binding)
        # Then: exact tree is carried, absent public commit stays absent, other settings survive.
        assert actual == {"LC_ALL": "C.UTF-8", "KAMERTON_SOURCE_TREE": "a" * 40}


def test_should_keep_exact_inputs_when_setup_git_is_explicit_and_path_is_empty(
    dotnet_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a source-owned SDK declaration and an already located real Git executable.
    host = _git_executable()
    monkeypatch.setenv("PATH", "")
    # When: capture propagates the explicit host through the actual project read-set provider.
    binding = source_binding.capture_source_binding(dotnet_repository, _ENGINE, git_executable=host)
    # Then: ambient command discovery is unnecessary and the consumed source remains bound.
    assert binding["source_commit"] is None
    assert _VERSION in cast(list[str], binding["source_input_paths"])


def test_should_refuse_unauthenticated_extra_version_field_when_the_source_leaf_is_closed(
    dotnet_repository: Path,
) -> None:
    # Given: the one compiled source-owned semantic-version resource, not a rulefile map.
    root = dotnet_repository
    (root / _VERSION).write_text(json.dumps({**_VERSIONS, "rule_digest": "a" * 64}))
    # When: a caller attempts to add a distinct unauthenticated meaning to the closed resource.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(root, _ENGINE)
    # Then: the shared boundary refuses instead of silently dropping the extra field.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_unset_inherited_source_claims_when_the_interpreted_launch_is_assembled() -> None:
    # Given: verified source has a tree but no designated public source commit.
    environment = source_binding.bound_source_environment(
        {}, {"source_tree": "a" * 40, "source_commit": None}
    )
    query = RuntimeQuery(
        Path("/source"), Path("/not-executed/python"), "python_triton", environment
    )
    # When: the ordinary fact-query argv is assembled, without launching Python or a device.
    argv = runtime_query_argv(query)
    # Then: ambient commit/tree are removed before the exact authenticated transport is assigned.
    assert argv[:5] == (
        "/usr/bin/env",
        "-u",
        "KAMERTON_SOURCE_COMMIT",
        "-u",
        "KAMERTON_SOURCE_TREE",
    )
    assert argv[5] == "KAMERTON_SOURCE_TREE=" + "a" * 40
    assert not any(value.startswith("KAMERTON_SOURCE_COMMIT=") for value in argv)


@pytest.mark.parametrize(
    "location",
    [pytest.param("project", id="project-task"), pytest.param("policy", id="root-policy-task")],
)
def test_should_refuse_unknown_task_inputs_when_a_custom_build_target_is_added(
    dotnet_repository: Path,
    location: str,
) -> None:
    # Given: current supported SDK projects do not execute arbitrary source-reading tasks.
    root = dotnet_repository
    path = _PROJECT if location == "project" else "Directory.Build.props"
    (root / path).write_text(
        '<Project><Target Name="ForeignTask">'
        '<Exec Command="read-extra-source" /></Target></Project>'
    )
    # When: a new custom task is introduced without a corresponding exact read-set provider.
    with pytest.raises(BenchmarkError, match="unresolved custom build target"):
        dotnet_solution_inputs(root, _SOLUTION)
    # Then: arbitrary task inputs cannot be silently omitted from a purported exact identity.
    assert (root / path).is_file()


def test_should_include_default_resource_when_the_sdk_consumes_a_new_resx_file(
    dotnet_repository: Path,
) -> None:
    # Given: SDK default embedded resources are actual source inputs, not unrelated documents.
    root = dotnet_repository
    path = "src/dotnet/Runner/Strings.resx"
    (root / path).write_text("<root />")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture default embedded resource")
    # When: source capture resolves the SDK's existing default-resource read set.
    binding = source_binding.capture_source_binding(root, _ENGINE)
    # Then: its original name, mode and bytes are retained in the consumed Git tree.
    assert path in cast(list[str], binding["source_input_paths"])
    assert input_tree_file(root, str(binding["source_tree"]), path) == b"<root />"
