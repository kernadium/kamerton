"""Actual SDK project read sets, including recursive references and embedded fixtures."""

from __future__ import annotations

import posixpath
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

from kamerton_smoke.input_ownership import (
    ANSWER_SOURCE_PATHS,
    current_answer_inputs,
    is_answer_input,
)

from ..jsonio import BenchmarkError, validate_relative_path
from ..runtime.benchmark_source_tree import input_tree_file, input_tree_paths, tracked_input_paths
from .dotnet_snapshot import (
    _CAS_ITEMS,
    _SNAPSHOT_ITEMS,
    _SNAPSHOT_PRIVATE_ITEMS,
    _SNAPSHOT_RESOURCES,
    _SNAPSHOT_TARGETS,
    _TEST_COVERAGE_TARGETS,
    _snapshot_error,
    _snapshot_imports,
    _snapshot_resources,
    answer_directory,
)

_ROOT_INPUTS = (".editorconfig", "Directory.Build.props", "Directory.Packages.props", "global.json")
_ITEM_KINDS = frozenset({"Compile", "EmbeddedResource", "AdditionalFiles", "Content", "None"})
_UNRESOLVED_INPUT_POLICY = frozenset(
    {
        "Import",
        "EnableDefaultCompileItems",
        "EnableDefaultEmbeddedResourceItems",
        "EnableDefaultItems",
        "DefaultItemExcludes",
        "DefaultItemExcludesInProjectFolder",
    }
)


def _verify_targets(document: ElementTree.Element) -> None:
    for target in document.iter("Target"):
        if target.attrib.get("Name") == "CreateEngineExecutableAlias":
            children = list(target)
            if (
                len(children) != 1
                or children[0].tag != "Copy"
                or children[0].attrib.get("SourceFiles")
                != "$(TargetDir)$(AssemblyName)$(ExeExtension)"
            ):
                raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved executable-alias input")
        elif target.attrib.get("Name") == "CompileNativeApiConsumer":
            if any(
                item.tag not in {"Target", "Error", "Csc", "ItemGroup", "FileWrites"}
                for item in target.iter()
            ):
                raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved native-consumer task")
            for compiler in target.iter("Csc"):
                if (
                    compiler.attrib.get("Sources")
                    != "$(MSBuildProjectDirectory)/$(NativeApiConsumerSource)"
                ):
                    raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved native-consumer source")
        else:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved custom build target")


@dataclass(frozen=True, slots=True)
class _DotnetSource:
    root: Path
    paths: frozenset[str]
    tree: str | None
    git_executable: Path | None

    def content(self, path: str) -> bytes:
        if self.tree is None and is_answer_input(path):
            logical_root, relative = path.split("/objects/", 1)
            return (
                answer_directory(self.root, logical_root) / ("objects/" + relative)
            ).read_bytes()
        if self.tree is not None and is_answer_input(path) and path not in self.paths:
            # Replay keeps the native Filename deduplication: this exact CAS payload
            # was compiled from its tracked shared-fixture copy, not a golden duplicate.
            suffix = path.split("/objects/", 1)[1]
            shared = "tests/conformance/selftest-fixtures/objects/" + suffix
            if shared in self.paths:
                path = shared
        return (
            (self.root / path).read_bytes()
            if self.tree is None
            else input_tree_file(self.root, self.tree, path, git_executable=self.git_executable)
        )

    def xml(self, path: str) -> ElementTree.Element:
        try:
            return ElementTree.fromstring(self.content(path))
        except (OSError, ElementTree.ParseError) as error:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "build XML input is unavailable") from error

    def relative(self, base: str, include: str) -> str:
        if any(character in include for character in ("$", "@", "*", "?", ";", "\\")):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved build item expression")
        path = validate_relative_path(
            posixpath.normpath(posixpath.join(base, include)), "build input"
        )
        if path not in self.paths:
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "build item is not retained source")
        if is_answer_input(path):
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE",
                "answer resources require the closed native snapshot item group",
            )
        if (
            self.tree is None
            and (self.root / path).resolve(strict=True) != (self.root / path).absolute()
        ):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "build item traverses a symlink")
        return path


def _ancestor_policy_inputs(source: _DotnetSource, base: str) -> set[str]:
    return {
        (directory / filename).as_posix()
        for directory in (PurePosixPath(base), *PurePosixPath(base).parents)
        for filename in (".editorconfig", "Directory.Build.props", "Directory.Build.targets")
        if (directory / filename).as_posix() in source.paths
    }


def _verify_project_policy(document: ElementTree.Element) -> None:
    _verify_targets(document)
    if any(
        item.tag in (_UNRESOLVED_INPUT_POLICY - {"Import"}) | {"Choose", "UsingTask", "ImportGroup"}
        for item in document.iter()
    ):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved project compile/import policy")
    if any(group.attrib for group in document.iter("ItemGroup")):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved conditional item group")


def _project_items(source: _DotnetSource, project: str) -> tuple[set[str], tuple[str, ...]]:
    tree = source.xml(project)
    _verify_project_policy(tree)
    base = PurePosixPath(project).parent.as_posix()
    inputs = {project, source.relative(base, "packages.lock.json")}
    imported, metadata_references = _snapshot_imports(source, project, tree)
    snapshot_resources = _snapshot_resources(source, project, tree)
    inputs.update(imported | snapshot_resources)
    inputs.update(
        path
        for path in source.paths
        if path.startswith(base + "/")
        and path.endswith((".cs", ".resx"))
        and not {"bin", "obj"}.intersection(PurePosixPath(path).relative_to(base).parts)
    )
    for value in tree.iter("NativeApiConsumerSource"):
        inputs.add(source.relative(base, value.text or ""))
    for item in tree.iter():
        if item.tag not in _ITEM_KINDS:
            continue
        if any(name in item.attrib for name in ("Remove", "Update", "Condition")):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved conditional build item")
        if "Include" not in item.attrib:
            continue
        include = item.attrib["Include"]
        if include == _SNAPSHOT_ITEMS and project == _SNAPSHOT_RESOURCES:
            if not snapshot_resources:
                raise _snapshot_error()
        else:
            inputs.add(source.relative(base, include))
    inputs.update(_ancestor_policy_inputs(source, base))
    if any(set(item.attrib) != {"Include"} or list(item) for item in tree.iter("ProjectReference")):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved project reference policy")
    references = tuple(
        source.relative(base, item.attrib["Include"]) for item in tree.iter("ProjectReference")
    )
    return inputs, (*references, *metadata_references)


def _verify_build_policy(source: _DotnetSource, inputs: set[str]) -> None:
    for path in inputs:
        if path.endswith((".props", ".targets")):
            if path in {_SNAPSHOT_TARGETS, _TEST_COVERAGE_TARGETS}:
                continue
            document = source.xml(path)
            _verify_targets(document)
            if any(
                item.tag
                in _UNRESOLVED_INPUT_POLICY
                | _ITEM_KINDS
                | _SNAPSHOT_PRIVATE_ITEMS
                | {"ProjectReference", "SnapshotProducerMetadataOwner", *_CAS_ITEMS}
                | {"KamertonAnswersRoot", "KAMERTON_ANSWERS_ROOT"}
                for item in document.iter()
            ):
                raise BenchmarkError(
                    "BENCH_ENGINE_SOURCE", "build policy adds unresolved input items"
                )


def _source_inputs(
    root: Path, source_tree: str | None, git_executable: Path | None
) -> _DotnetSource:
    paths = (
        input_tree_paths(root, source_tree, git_executable=git_executable)
        if source_tree is not None
        else tracked_input_paths(root, git_executable=git_executable)
    )
    selected = _DotnetSource(root, frozenset(paths), source_tree, git_executable)
    if source_tree is None and set(ANSWER_SOURCE_PATHS).issubset(paths):
        answers = current_answer_inputs(root, selected.content)
        return _DotnetSource(root, frozenset((*paths, *answers)), source_tree, git_executable)
    return selected


def _project_closure(
    source: _DotnetSource, pending: list[str], inputs: set[str]
) -> tuple[str, ...]:
    seen: set[str] = set()
    while pending:
        project_path = pending.pop()
        if project_path in seen:
            continue
        seen.add(project_path)
        values, references = _project_items(source, project_path)
        inputs.update(values)
        pending.extend(references)
    for name in ("Directory.Build.targets", "NuGet.Config", "nuget.config", ".globalconfig"):
        if name in source.paths:
            inputs.add(name)
    if not inputs.issubset(source.paths):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "required build input is not retained")
    _verify_build_policy(source, inputs)
    return tuple(sorted(inputs, key=lambda path: path.encode("utf-8")))


def dotnet_project_inputs(
    root: Path,
    projects: Sequence[str],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """The exact project builds actually registered, with their recursive project references."""
    source = _source_inputs(root, source_tree, git_executable)
    if not projects or list(projects) != sorted(set(projects)):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "build project roots must be sorted unique")
    pending = [source.relative("", project) for project in projects]
    if any(not project.endswith(".csproj") for project in pending):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "registered build root is not a C# project")
    inputs = {"spec/quality-gates.json", "spec/dotnet-package-layout.json", *_ROOT_INPUTS}
    return _project_closure(source, pending, inputs)


def dotnet_solution_inputs(
    root: Path, solution: str, *, source_tree: str | None = None, git_executable: Path | None = None
) -> tuple[str, ...]:
    """Read a flat .slnx solution graph, failing closed on folders or unexamined syntax."""
    source = _source_inputs(root, source_tree, git_executable)
    solution = source.relative("", solution)
    if not solution.endswith(".slnx"):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "registered build root is not a .NET solution")
    document = source.xml(solution)
    if document.tag != "Solution" or document.attrib or (document.text or "").strip():
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "registered solution format differs")
    inputs = {solution, "spec/quality-gates.json", "spec/dotnet-package-layout.json", *_ROOT_INPUTS}
    children = list(document)
    if not children:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "solution has no source projects")
    pending: list[str] = []
    for child in children:
        if (
            child.tag != "Project"
            or set(child.attrib) != {"Path"}
            or list(child)
            or (child.text or "").strip()
            or (child.tail or "").strip()
        ):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "unresolved solution project configuration")
        project = source.relative(PurePosixPath(solution).parent.as_posix(), child.attrib["Path"])
        if not project.endswith(".csproj"):
            raise BenchmarkError("BENCH_ENGINE_SOURCE", "registered build root is not a C# project")
        pending.append(project)
    return _project_closure(source, pending, inputs)
