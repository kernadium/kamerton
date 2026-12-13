"""Regression controls for the actual project-based benchmark build authority."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.compiler_inputs.dotnet_source_inputs import dotnet_project_inputs
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime import source_binding
from kamerton_smoke.input_ownership import input_consumers
from kamerton_smoke.source_inputs import SourceInputError, input_tree_file, verified_input_tree

from sources.test_dotnet_consumed_inputs import dotnet_repository
from sources.test_source_input_tree import _git, source_repository
from tools.quality.tests.native_toolchains.answer_fixture_support import answer_fixture_files

__all__ = ["dotnet_repository", "source_repository"]

_ENGINE = "dotnet_educational"
_PROJECT = "src/dotnet/Runner/Runner.csproj"
_LAYOUT = "spec/dotnet-package-layout.json"
_QUALITY = "spec/quality-gates.json"


def test_should_exclude_unbuilt_solution_members_when_actual_project_commands_define_the_readset(
    dotnet_repository: Path,
) -> None:
    # Given: the registered benchmark builds a project and not its containing solution.
    root = dotnet_repository
    before = source_binding.capture_source_binding(root, _ENGINE)
    paths = cast(list[str], before["source_input_paths"])
    # When: only the unconsumed solution file changes in an otherwise committed checkout.
    (root / "src/dotnet/Fixture.slnx").write_text("<Solution />")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture unrelated solution edit")
    after = source_binding.capture_source_binding(root, _ENGINE)
    # Then: exact recursive project inputs bind; an unbuilt solution is not a coarse source union.
    assert _PROJECT in paths and "src/dotnet/Library/Library.cs" in paths
    assert "src/dotnet/Fixture.slnx" not in paths
    assert before["source_tree"] == after["source_tree"]


def test_should_bind_every_registered_project_when_the_actual_build_runs_multiple_commands(
    dotnet_repository: Path,
) -> None:
    # Given: a second independent build command, like the educational support test projects.
    root = dotnet_repository
    extra = "src/dotnet/Support/Support.csproj"
    directory = root / "src/dotnet/Support"
    directory.mkdir()
    (directory / "Support.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk" />')
    (directory / "Support.cs").write_text("class Support {}")
    (directory / "packages.lock.json").write_text("{}")
    registry = json.loads((root / _QUALITY).read_bytes())
    commands = registry["components"][0]["gates"]["build"]
    command = list(commands[0])
    command[2] = extra
    commands.append(command)
    (root / _QUALITY).write_text(json.dumps(registry))
    layout = json.loads((root / _LAYOUT).read_bytes())
    layout["consumed_inputs"][_ENGINE]["dotnet_projects"] = sorted([_PROJECT, extra])
    (root / _LAYOUT).write_text(json.dumps(layout))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture actual multiple project commands")
    # When: the one shared provider captures that configured build closure.
    before = source_binding.capture_source_binding(root, _ENGINE)
    (directory / "Support.cs").write_text("class ChangedSupport {}")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture consumed support source edit")
    after = source_binding.capture_source_binding(root, _ENGINE)
    # Then: independent consumed roots change the exact tree, and replay uses original metadata.
    assert before["source_tree"] != after["source_tree"]
    source_binding.verify_source_binding(root, root, _ENGINE, before)
    assert (
        input_tree_file(root, str(before["source_tree"]), extra)
        == (directory / "Support.csproj").read_bytes()
    )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing-root", id="undeclared-registered-project"),
        pytest.param("foreign-profile", id="unresolved-property"),
        pytest.param("restore-policy", id="changed-restore-policy"),
        pytest.param("duplicate", id="duplicate-build-root"),
        pytest.param("solution-shape", id="obsolete-solution-declaration"),
    ],
)
def test_should_refuse_inexact_build_declarations_when_registered_project_inputs_change(
    dotnet_repository: Path,
    fault: str,
) -> None:
    # Given: one source-owned project closure and the benchmark's actual registry command.
    root = dotnet_repository
    registry = json.loads((root / _QUALITY).read_bytes())
    commands = registry["components"][0]["gates"]["build"]
    layout = json.loads((root / _LAYOUT).read_bytes())
    declaration = layout["consumed_inputs"][_ENGINE]
    # When: roots/profile/restore effects diverge from the exact supported configured read set.
    if fault == "missing-root":
        declaration["dotnet_projects"] = []
    elif fault == "foreign-profile":
        commands[0].append("-p:CustomInputs=other")
    elif fault == "restore-policy":
        commands[0].remove("--no-restore")
    elif fault == "duplicate":
        commands.append(list(commands[0]))
    else:
        declaration["dotnet_solution"] = "src/dotnet/Fixture.slnx"
        del declaration["dotnet_projects"]
    (root / _QUALITY).write_text(json.dumps(registry))
    (root / _LAYOUT).write_text(json.dumps(layout))
    # Then: no full-solution approximation or old public declaration shape is admitted.
    with pytest.raises(BenchmarkError):
        source_binding.declared_source_inputs(root, _ENGINE)


def test_should_refuse_unsorted_project_roots_when_the_exact_provider_is_called(
    dotnet_repository: Path,
) -> None:
    # Given: explicit actual roots, not an order-dependent or duplicate project census.
    # When: the shared read-set provider receives a noncanonical declaration.
    # Then: even before compiler execution, it refuses rather than silently normalizing it.
    with pytest.raises(BenchmarkError, match="sorted unique"):
        dotnet_project_inputs(dotnet_repository, [_PROJECT, _PROJECT])


def test_should_select_engine_and_refuse_owner_contradiction_when_build_embeds_coverage_policy(
    dotnet_repository: Path,
) -> None:
    # Given: a genuine engine project acquires a coverage-policy resource read.
    root = dotnet_repository
    policy = "spec/decisions/COV-001.json"
    target = root / policy
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}")
    project = root / _PROJECT
    project.write_text(
        project.read_text().replace(
            "</Project>",
            '<ItemGroup><EmbeddedResource Include="../../../'
            + policy
            + '" /></ItemGroup></Project>',
        )
    )
    _git(root, "add", ".")
    # When: the existing native provider resolves the actual declared project read.
    paths = dotnet_project_inputs(root, [_PROJECT])
    components = source_binding.source_components(root)
    # Then: the build edit selects its engine; policy ownership cannot be silently overridden.
    assert policy in paths
    assert _ENGINE in input_consumers(_PROJECT, components)
    assert _ENGINE not in input_consumers(policy, components)
    with pytest.raises(BenchmarkError, match="consumed input contradicts its declared owner"):
        source_binding.declared_source_inputs(root, _ENGINE)


_ROOT = Path(__file__).resolve().parents[4]
_TARGETS = "src/dotnet/SnapshotProducer.targets"
_ARTIFACTS = "src/dotnet/Kamerton.SnapshotArtifacts/Kamerton.SnapshotArtifacts.csproj"
_SELFTEST = "tests/conformance/selftest-fixtures/objects/sha256"
_GOLDEN = "docs/evidence/goldens/v1/objects/sha256"
_MANIFEST = "tests/conformance/selftest-fixtures/manifest.json"
_RELEASE_OVERFLOW_GROUP = (
    "<PropertyGroup Condition=\"'$(Configuration)' == 'Release'\">"
    "<CheckForOverflowUnderflow>false</CheckForOverflowUnderflow></PropertyGroup>"
)


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _install_targets(root: Path, *, owner: bool = False) -> None:
    _write(root, _TARGETS, (_ROOT / _TARGETS).read_text(encoding="utf-8"))
    project = root / _PROJECT
    addition = '<Import Project="../SnapshotProducer.targets" />'
    if owner:
        addition += (
            "<PropertyGroup><SnapshotProducerMetadataOwner>true"
            "</SnapshotProducerMetadataOwner></PropertyGroup>"
        )
        for name, text in {
            "Runner.Runner.csproj": "<Project><ItemGroup><ProjectReference "
            'Include="../Library/Library.csproj" /></ItemGroup></Project>',
            "Program.cs": "class ProducerProgram {}",
            "packages.lock.json": "{}",
        }.items():
            _write(root, f"src/dotnet/Runner.Runner/{name}", text)
    project.write_text(project.read_text().replace("</Project>", addition + "</Project>"))
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture native producer targets")


def test_should_replay_original_subset_when_native_targets_and_runner_graph_change(
    dotnet_repository: Path,
) -> None:
    # Given: native MSBuild targets obtain the metadata owner's actual executable graph.
    root = dotnet_repository
    _install_targets(root, owner=True)
    paths = dotnet_project_inputs(root, [_PROJECT])
    assert {
        _TARGETS,
        "src/dotnet/Runner.Runner/Runner.Runner.csproj",
        "src/dotnet/Runner.Runner/Program.cs",
        "src/dotnet/Runner.Runner/packages.lock.json",
        "src/dotnet/Library/Library.csproj",
        "src/dotnet/Library/packages.lock.json",
    } <= set(paths)
    retained = verified_input_tree(root, paths)
    # When: current targets are later changed beyond the supported task grammar.
    target = root / _TARGETS
    target.write_text(
        target.read_text()
        .replace("<MSBuild", "<UnknownTask")
        .replace("</MSBuild>", "</UnknownTask>")
    )
    # Then: replay uses retained native inputs, not current metadata or a manual closure.
    assert dotnet_project_inputs(root, [_PROJECT], source_tree=retained.tree) == paths
    with pytest.raises(BenchmarkError):
        dotnet_project_inputs(root, [_PROJECT])


def test_should_bind_release_overflow_behavior_when_snapshot_input_discovery_must_not_change(
    dotnet_repository: Path,
) -> None:
    # Given: the actual snapshot producer graph and its original authenticated project bytes.
    root = dotnet_repository
    _install_targets(root, owner=True)
    before = source_binding.capture_source_binding(root, _ENGINE)
    project = root / _PROJECT
    project.write_text(
        project.read_text().replace("</Project>", _RELEASE_OVERFLOW_GROUP + "</Project>")
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture Release-only overflow behavior")

    # When: only the exact supported scalar compile behavior is added to the native project.
    after = source_binding.capture_source_binding(root, _ENGINE)
    paths = dotnet_project_inputs(root, [_PROJECT])

    # Then: discovery is unchanged, but the retained source identity includes that actual XML.
    assert before["source_input_paths"] == after["source_input_paths"]
    assert before["source_tree"] != after["source_tree"]
    assert input_tree_file(root, str(after["source_tree"]), _PROJECT) == project.read_bytes()
    assert {_PROJECT, _TARGETS, "src/dotnet/Runner.Runner/Program.cs"} <= set(paths)

    # Afterwards, current XML introduces an unsupported conditional build behavior.
    project.write_text(project.read_text().replace("'Release'", "'Debug'"))

    # Retained replay stays exact while the current unsupported form refuses.
    assert dotnet_project_inputs(root, [_PROJECT], source_tree=str(after["source_tree"])) == paths
    source_binding.verify_source_binding(root, root, _ENGINE, after)
    with pytest.raises(BenchmarkError, match="unresolved snapshot build input"):
        dotnet_project_inputs(root, [_PROJECT])


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ("<PropertyGroup ", '<PropertyGroup Label="other" '),
        ("'Release'", "'Debug'"),
        ("$(Configuration)", "$(InputSelector)"),
        ("false", "true"),
        ("<CheckForOverflowUnderflow>", '<CheckForOverflowUnderflow Condition="true">'),
        ("false", "false<OtherProperty />"),
        ("</PropertyGroup>", "<DefaultItemExcludes>other/**</DefaultItemExcludes></PropertyGroup>"),
        ("CheckForOverflowUnderflow", "SnapshotProducerMetadataOwner"),
    ),
    ids=(
        "group-attribute",
        "other-configuration",
        "input-condition",
        "other-value",
        "scalar-attribute",
        "nested-scalar",
        "additional-input-property",
        "conditional-owner",
    ),
)
def test_should_refuse_attributed_snapshot_groups_when_outside_exact_release_overflow_behavior(
    dotnet_repository: Path, old: str, new: str
) -> None:
    # Given: the real snapshot import and one well-formed mutation of its scalar-only group.
    root = dotnet_repository
    _install_targets(root, owner=True)
    project = root / _PROJECT
    group = _RELEASE_OVERFLOW_GROUP.replace(old, new)
    text = project.read_text()
    if old == "CheckForOverflowUnderflow":
        # Keep exactly one otherwise-valid owner, so its conditional group causes refusal.
        text = text.replace(
            "<SnapshotProducerMetadataOwner>true</SnapshotProducerMetadataOwner>", ""
        )
        group = group.replace(">false<", ">true<")
    project.write_text(text.replace("</Project>", group + "</Project>"))

    # When: source discovery reads the actual changed project XML.
    # Then: unknown conditions, metadata-owner changes and input-bearing properties refuse.
    expected = (
        "unresolved project compile/import policy"
        if old == "</PropertyGroup>"
        else "unresolved snapshot build input"
    )
    with pytest.raises(BenchmarkError, match=expected):
        dotnet_project_inputs(root, [_PROJECT])


def test_should_resolve_actual_metadata_projects_when_supported_target_inputs_change(
    dotnet_repository: Path,
) -> None:
    # Given: the real native target asks a different actual project for producer metadata.
    root = dotnet_repository
    _install_targets(root, owner=True)
    extra = "src/dotnet/Extra/Extra.csproj"
    _write(root, extra, "<Project />")
    _write(root, "src/dotnet/Extra/packages.lock.json", "{}")
    _write(root, "src/dotnet/Extra/Extra.cs", "class Extra {}")
    target = root / _TARGETS
    target.write_text(
        target.read_text()
        .replace(
            "../$(MSBuildProjectName).Runner/$(MSBuildProjectName).Runner.csproj",
            "../Extra/Extra.csproj",
        )
        .replace("GetSnapshotProducerProjectInputs", "ResolveProducerGraph")
    )
    _git(root, "add", ".")
    # When: semantic input discovery reads the target rather than a copied XML specimen.
    paths = dotnet_project_inputs(root, [_PROJECT])
    # Then: the actual project, source and lock appear; an old generated closure does not.
    assert {extra, "src/dotnet/Extra/Extra.cs", "src/dotnet/Extra/packages.lock.json"} <= set(paths)
    assert "src/dotnet/Runner.Runner/Runner.Runner.csproj" not in paths


@pytest.mark.parametrize(
    ("relative", "old", "new"),
    (
        (_PROJECT, "../SnapshotProducer.targets", "../Other.targets"),
        (_TARGETS, "<MSBuild", "<Exec"),
        (_TARGETS, "GetAssemblyAttributes;AssignTargetPaths", "BeforeBuild"),
        (_TARGETS, "'$(SnapshotProducerMetadataOwner)' == 'true'", "'true' == 'true'"),
        (_TARGETS, "$(MSBuildProjectFullPath)", "$(UnresolvedInput)"),
    ),
    ids=("unrelated-import", "task", "target", "condition", "unknown-property"),
)
def test_should_refuse_native_inputs_when_the_target_graph_changes(
    dotnet_repository: Path, relative: str, old: str, new: str
) -> None:
    # Given: the real supported native target graph, with one well-formed semantic mutation.
    root = dotnet_repository
    _install_targets(root)
    path = root / relative
    text = path.read_text()
    assert text.count(old) == 1
    changed = text.replace(old, new)
    if old == "<MSBuild":
        changed = changed.replace("</MSBuild>", "</Exec>")
    # When: that changed graph is read as actual SDK input metadata.
    path.write_text(changed)
    # Then: unknown imports, tasks, targets, conditions or expressions cannot be omitted.
    with pytest.raises(BenchmarkError):
        dotnet_project_inputs(root, [_PROJECT])


def _cas(root: Path, prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode()).hexdigest()
    relative = f"{prefix}/{digest[:2]}/{digest}"
    _write(root, relative, payload)
    return relative


def _install_cas(root: Path) -> tuple[str, str, str, str]:
    # Use actual native items, without a duplicate test-owned MSBuild grammar.
    text = (_ROOT / _ARTIFACTS).read_text(encoding="utf-8")
    first_group = text.split("<ItemGroup>", 1)[1].split("</ItemGroup>", 1)[0]
    properties = text.split("<PropertyGroup>", 1)[1].split("</PropertyGroup>", 1)[0]
    _write(
        root,
        _ARTIFACTS,
        "<Project><PropertyGroup>"
        + properties
        + "</PropertyGroup><ItemGroup>"
        + first_group
        + "</ItemGroup></Project>",
    )
    _write(root, str(Path(_ARTIFACTS).parent / "packages.lock.json"), "{}")
    files, members = answer_fixture_files()
    for path, payload in files.items():
        _write(root, path, payload if isinstance(payload, str) else payload.decode())
    duplicate = next(
        path
        for path in members
        if path.startswith(_GOLDEN + "/")
        and isinstance(files[path], bytes)
        and b'"artifact_set_kind"' in files[path]
    )
    payload = files[duplicate]
    assert isinstance(payload, bytes)
    selftest = _cas(root, _SELFTEST, payload.decode())
    golden = next(path for path in members if path.startswith(_GOLDEN + "/") and path != duplicate)
    unique = _cas(root, _SELFTEST, "selftest-only payload")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture native snapshot items")
    return selftest, duplicate, golden, unique


def test_should_consume_native_cas_inputs_when_duplicate_golden_members_are_removed(
    dotnet_repository: Path,
) -> None:
    # Given: native CAS items with two roots and one physically duplicated payload name.
    root = dotnet_repository
    selftest, duplicate, golden, unique = _install_cas(root)
    # When: the actual SDK input resolver applies the native duplicate-removal rule.
    paths = dotnet_project_inputs(root, [_ARTIFACTS])
    # Then: only consumed copies plus manifest are retained and replayed.
    assert {_ARTIFACTS, _MANIFEST, selftest, golden, unique} <= set(paths)
    assert duplicate not in paths
    retained = verified_input_tree(root, paths)
    assert dotnet_project_inputs(root, [_ARTIFACTS], source_tree=retained.tree) == paths


def test_should_bind_external_answers_when_native_resources_are_built_and_replayed(
    dotnet_repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: real native item grammar, source-owned selectors and separately placed answers.
    root = dotnet_repository
    _, _, golden, _ = _install_cas(root)
    external = root.parent / "external-answers"
    for logical in (_GOLDEN, "docs/evidence/goldens/tolerance-calibration"):
        shutil.copytree(root / logical, external / logical)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(external))
    (root / golden).unlink()
    # When: current native inputs are authenticated, captured and replayed without that store.
    paths = dotnet_project_inputs(root, [_ARTIFACTS])
    retained = verified_input_tree(root, paths)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(root / "absent-replay-store"))
    # Then: immutable replay needs no ambient answers or fallback to the source-local copy.
    assert golden in paths
    assert dotnet_project_inputs(root, [_ARTIFACTS], source_tree=retained.tree) == paths


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("extra", id="unreferenced-cas"),
        pytest.param("bytes", id="changed-declared-cas"),
        pytest.param("missing", id="missing-declared-cas"),
        pytest.param("symlink", id="aliased-declared-cas"),
    ),
)
def test_should_refuse_external_resources_when_native_membership_or_custody_differs(
    dotnet_repository: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: valid source-local data must not conceal a faulty explicit external selection.
    root = dotnet_repository
    _, _, golden, _ = _install_cas(root)
    external = root.parent / "external-answers"
    for logical in (_GOLDEN, "docs/evidence/goldens/tolerance-calibration"):
        shutil.copytree(root / logical, external / logical)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(external))
    path = external / golden
    # When: a real native wildcard member or a selected payload changes.
    if fault == "extra":
        _cas(external, _GOLDEN, "not source-declared")
    elif fault == "bytes":
        path.write_bytes(b"x" * path.stat().st_size)
    elif fault == "missing":
        path.unlink()
    else:
        path.unlink()
        path.symlink_to(root / golden)
    # Then: the normal source resolver refuses before any native compile is accepted.
    with pytest.raises((BenchmarkError, SourceInputError, ValueError, OSError)):
        dotnet_project_inputs(root, [_ARTIFACTS])


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ("objects/sha256/*/*", "objects/sha256/**/*"),
        ('MatchOnMetadata="Filename"', 'MatchOnMetadata="Identity"'),
        ("@(_SelftestObject);@(_GoldenObject)", "@(_UnknownObject)"),
        ("Kamerton.SnapshotArtifacts.Selftest.%(Filename)", "Changed.%(Filename)"),
        ("<ItemGroup>", '<ItemGroup Condition="true">'),
    ),
    ids=("wildcard", "dedup", "unknown-expression", "logical-name", "conditional-group"),
)
def test_should_refuse_native_inputs_when_cas_item_semantics_change(
    dotnet_repository: Path, old: str, new: str
) -> None:
    # Given: one changed native wildcard, deduplication, resource or condition expression.
    root = dotnet_repository
    _install_cas(root)
    project = root / _ARTIFACTS
    text = project.read_text()
    assert old in text
    # When: the current project metadata carries that changed expression.
    project.write_text(text.replace(old, new, 1))
    # Then: no approximate input vector substitutes for the unsupported native readset.
    with pytest.raises(BenchmarkError):
        dotnet_project_inputs(root, [_ARTIFACTS])


@pytest.mark.parametrize(
    "fault", ("untracked", "symlink", "unsafe-name"), ids=("untracked", "symlink", "unsafe-name")
)
def test_should_refuse_cas_members_when_they_are_not_regular_tracked_native_inputs(
    dotnet_repository: Path, fault: str
) -> None:
    # Given: actual native CAS inputs with one untracked, aliased or unsafe member.
    root = dotnet_repository
    selftest, _, _, _ = _install_cas(root)
    # When: the planted member changes the actual wildcard readset.
    if fault == "untracked":
        _cas(root, _SELFTEST, "untracked payload")
    elif fault == "symlink":
        path = root / selftest
        path.unlink()
        path.symlink_to(root / _MANIFEST)
    else:
        _write(root, f"{_SELFTEST}/zz/invalid", "not a CAS member")
        _git(root, "add", ".")
    # Then: unsupported member custody cannot produce a claimed exact input subset.
    with pytest.raises((BenchmarkError, SourceInputError)):
        dotnet_project_inputs(root, [_ARTIFACTS])
