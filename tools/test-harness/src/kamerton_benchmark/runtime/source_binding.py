"""Build/result source binding through the existing family-layout declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kamerton_smoke.input_ownership import (
    HARDWARE_LIMITS_COMPONENT_ID,
    input_consumers,
    mojo_has_standalone_cpu_gates,
)
from kamerton_smoke.mojo_source_inputs import MojoConsumedInputScope, mojo_project_inputs

from ..compiler_inputs.cpp import CompilerInputContext, compiler_project_inputs
from ..compiler_inputs.cpp import retain_compiler_receipt as retain_cpp_compiler_receipt
from ..compiler_inputs.dotnet_source_inputs import declared_dotnet_inputs
from ..compiler_inputs.rust import CompilerInputContext as RustCompilerInputContext
from ..compiler_inputs.rust import compiler_project_inputs as rust_compiler_project_inputs
from ..compiler_inputs.rust import retain_compiler_receipt as retain_rust_compiler_receipt
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from .benchmark_source_tree import (
    BenchmarkSourceError,
    commit_tree_object,
    project_consumed_versions,
    source_json,
    untracked_input_candidates,
    verified_input_tree,
    verify_input_tree_object,
)
from .python_source_closure import python_project_inputs

VERSION_FIELDS = ("spec_versions", "file_format_versions", "protocol_versions")
SOURCE_BINDING_REFERENCE_VARIABLE = "KAMERTON_SOURCE_BINDING_REFERENCE"
SOURCE_BINDING_ARTIFACT_PATH = "source-binding.json"
SOURCE_FIELDS = (
    "source_commit",
    "source_tree",
    "source_object_format",
    "source_input_paths",
    *VERSION_FIELDS,
)
_QUALITY_PATH = "spec/quality-gates.json"
# Derived: source component roots contain the src/<family> pair.
_MINIMUM_SOURCE_ROOT_PARTS = 2

__all__ = [
    "SOURCE_BINDING_ARTIFACT_PATH",
    "SOURCE_BINDING_REFERENCE_VARIABLE",
    "SOURCE_FIELDS",
    "VERSION_FIELDS",
    "bound_source_environment",
    "capture_source_binding",
    "compiler_runtime_inputs",
    "consumed_versions",
    "declared_source_inputs",
    "input_consumers",
    "require_consumed_versions",
    "source_components",
    "source_projection",
    "verify_release_source",
    "verify_source_binding",
]


@dataclass(frozen=True, slots=True)
class _InputComponent:
    component_id: str
    path: Path


def _components_from_registry(registry: JsonObject) -> tuple[_InputComponent, ...]:
    return tuple(
        _InputComponent(
            require_string(row["component_id"], "source owner"),
            Path(require_string(row["path"], "source owner root")),
        )
        for value in require_array(registry["components"], "source components")
        for row in (require_object(value, "source component"),)
    )


def source_components(
    root: Path, *, source_tree: str | None = None, git_executable: Path | None = None
) -> tuple[_InputComponent, ...]:
    registry = source_json(root, _QUALITY_PATH, source_tree, git_executable)
    return _components_from_registry(registry)


def compiler_runtime_inputs(
    root: Path, engine_id: str, *, standalone_cpu: bool = False
) -> list[JsonValue]:
    """Derive proof references from the source-owned layout, never from the caller's plan."""
    family = engine_id.split("_", 1)[0]
    if family not in {"cpp", "rust"}:
        return []
    layout = load_json(root / f"spec/{family}-package-layout.json", "compiler proof layout")
    declarations = require_object(layout.get("consumed_inputs", {}), "compiler input providers")
    declaration = require_object(declarations.get(engine_id, {}), "compiler input provider")
    if "compiler_inputs" not in declaration:
        return []  # Historical explicit-input layouts do not claim compiler proof.
    references: list[JsonValue] = []
    if family == "rust":
        retain_rust_compiler_receipt(root, engine_id, references, standalone_cpu=standalone_cpu)
    else:
        retain_cpp_compiler_receipt(root, engine_id, references)
    return references


def _declared_owner_family(components: tuple[_InputComponent, ...], engine_id: str) -> str:
    owners = [row for row in components if row.component_id == engine_id]
    if len(owners) != 1 or len(owners[0].path.parts) < _MINIMUM_SOURCE_ROOT_PARTS:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source owner is missing or ambiguous")
    if owners[0].path.parts[0] != "src" and engine_id != HARDWARE_LIMITS_COMPONENT_ID:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "component source layout is not designated")
    return "cpp" if engine_id == HARDWARE_LIMITS_COMPONENT_ID else owners[0].path.parts[1]


@dataclass(frozen=True, slots=True)
class _DeclaredSourceOptions:
    source_tree: str | None = None
    git_executable: Path | None = None
    evidence: tuple[Path, JsonObject] | None = None
    standalone_cpu: bool = False


@dataclass(frozen=True, slots=True)
class _DeclaredOwner:
    engine_id: str
    family: str


@dataclass(frozen=True, slots=True)
class _DeclaredLayout:
    layout: JsonObject
    declaration: JsonObject
    quality_registry: JsonObject


def declared_source_inputs(
    root: Path,
    engine_id: str,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
    standalone_cpu: bool = False,
) -> tuple[tuple[str, ...], JsonObject]:
    """The builder declares its exact read set; selection is never substituted for it."""
    return _resolve_declared_source_inputs(
        root,
        engine_id,
        _DeclaredSourceOptions(
            source_tree=source_tree,
            git_executable=git_executable,
            standalone_cpu=standalone_cpu,
        ),
    )


def _resolve_declared_source_inputs(
    root: Path,
    engine_id: str,
    options: _DeclaredSourceOptions,
) -> tuple[tuple[str, ...], JsonObject]:
    registry = source_json(root, _QUALITY_PATH, options.source_tree, options.git_executable)
    components = _components_from_registry(registry)
    family = _declared_owner_family(components, engine_id)
    layout_path = "spec/" + family + "-package-layout.json"
    layout = source_json(root, layout_path, options.source_tree, options.git_executable)
    if "consumed_inputs" not in layout:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "family has not declared exact consumed inputs")
    declarations = require_object(
        layout.get("consumed_inputs"), "actual consumed-input declarations"
    )
    declaration = require_object(declarations.get(engine_id), "actual engine consumed inputs")
    paths = _declared_family_paths(
        root,
        _DeclaredOwner(engine_id=engine_id, family=family),
        _DeclaredLayout(layout=layout, declaration=declaration, quality_registry=registry),
        options,
    )
    versions = project_consumed_versions(
        root,
        paths,
        declaration,
        source_tree=options.source_tree,
        git_executable=options.git_executable,
    )
    if not {_QUALITY_PATH, layout_path}.issubset(paths):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "consumed declaration omits its build metadata")
    if any(engine_id not in input_consumers(path, components) for path in paths):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "consumed input contradicts its declared owner")
    return paths, versions


def _declared_family_paths(
    root: Path,
    owner: _DeclaredOwner,
    metadata: _DeclaredLayout,
    options: _DeclaredSourceOptions,
) -> tuple[str, ...]:
    if owner.family == "python":
        require_exact_fields(
            metadata.declaration, frozenset({"versions_path", "version_keys"}), "consumed inputs"
        )
        return python_project_inputs(
            root,
            owner.engine_id,
            metadata.layout,
            source_tree=options.source_tree,
            git_executable=options.git_executable,
        )
    if owner.family == "rust" and "compiler_inputs" in metadata.declaration:
        require_exact_fields(
            metadata.declaration,
            frozenset({"compiler_inputs", "build_index", "versions_path", "version_keys"}),
            "consumed inputs",
        )
        return rust_compiler_project_inputs(
            root,
            owner.engine_id,
            metadata.declaration,
            RustCompilerInputContext(
                options.source_tree,
                options.git_executable,
                options.evidence,
                standalone_cpu=options.standalone_cpu,
            ),
        )
    if owner.family == "cpp" and "compiler_inputs" in metadata.declaration:
        require_exact_fields(
            metadata.declaration,
            frozenset({"compiler_inputs", "versions_path", "version_keys"}),
            "native compiler inputs",
        )
        return compiler_project_inputs(
            root,
            owner.engine_id,
            metadata.declaration,
            CompilerInputContext(options.source_tree, options.git_executable, options.evidence),
        )
    if owner.family == "dotnet" and (
        "dotnet_projects" in metadata.declaration or "dotnet_solution" in metadata.declaration
    ):
        return declared_dotnet_inputs(
            root,
            owner.engine_id,
            metadata.declaration,
            options.source_tree,
            options.git_executable,
        )
    if owner.family == "mojo":
        return mojo_project_inputs(
            root,
            metadata.layout,
            scope=MojoConsumedInputScope(
                standalone_cpu=options.standalone_cpu,
                require_standalone_static=mojo_has_standalone_cpu_gates(metadata.quality_registry),
            ),
            source_tree=options.source_tree,
            git_executable=options.git_executable,
        )
    require_exact_fields(
        metadata.declaration,
        frozenset({"paths", "versions_path", "version_keys"}),
        "consumed inputs",
    )
    return tuple(
        validate_relative_path(require_string(value, "consumed input"), "consumed input")
        for value in require_array(metadata.declaration["paths"], "consumed-input paths")
    )


def consumed_versions(document: JsonObject) -> JsonObject:
    """Versions name consumed numerical/state meanings, formats and protocols, not rules."""
    versions: JsonObject = {}
    for field in VERSION_FIELDS:
        values = require_object(document.get(field), field)
        versions[field] = {
            require_string(name, "consumed version identity"): require_string(
                value, "consumed version"
            )
            for name, value in sorted(values.items())
        }
    return versions


def require_consumed_versions(observed: JsonObject, expected: JsonObject) -> None:
    """Reject missing, extra or unsupported consumed meanings at the shared boundary."""
    if consumed_versions(observed) != consumed_versions(expected):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "consumed spec/format/protocol versions differ")


def _verify_commit_source_closure(
    root: Path,
    engine_id: str,
    commit: str,
    expected: tuple[tuple[str, ...], JsonObject],
    *,
    git_executable: Path | None = None,
) -> None:
    """Reconstruct a claimed commit's complete Python owner closure and compare both sets."""
    commit_tree = commit_tree_object(root, commit, git_executable=git_executable)
    components = source_components(root, source_tree=commit_tree, git_executable=git_executable)
    owners = [row for row in components if row.component_id == engine_id]
    if len(owners) != 1 or len(owners[0].path.parts) < _MINIMUM_SOURCE_ROOT_PARTS:
        raise BenchmarkSourceError("claimed commit source owner is missing or ambiguous")
    family = "cpp" if engine_id == HARDWARE_LIMITS_COMPONENT_ID else owners[0].path.parts[1]
    if family != "python":
        return
    complete = declared_source_inputs(
        root, engine_id, source_tree=commit_tree, git_executable=git_executable
    )
    if complete != expected:
        raise BenchmarkSourceError(
            "bound Python source closure differs from the complete claimed commit"
        )


def capture_source_binding(
    root: Path,
    engine_id: str,
    *,
    git_executable: Path | None = None,
    public_commit: str | None = None,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Only a separately supplied release commit may appear in a public source projection."""
    try:
        paths, versions = declared_source_inputs(
            root, engine_id, git_executable=git_executable, standalone_cpu=standalone_cpu
        )
        components = source_components(root)
        if any(
            engine_id in input_consumers(path, components)
            for path in untracked_input_candidates(root, git_executable=git_executable)
        ):
            raise BenchmarkSourceError("untracked or ignored candidate input must be resolved")
        tree = verified_input_tree(root, paths, git_executable=git_executable)
        _verify_commit_source_closure(
            root, engine_id, tree.commit, (paths, versions), git_executable=git_executable
        )
        committed = declared_source_inputs(
            root,
            engine_id,
            source_tree=tree.tree,
            git_executable=git_executable,
            standalone_cpu=standalone_cpu,
        )
        if committed != (paths, versions):
            raise BenchmarkSourceError("consumed declaration differs from its recorded Git tree")
        if public_commit is not None:
            if public_commit != tree.commit:
                _verify_commit_source_closure(
                    root, engine_id, public_commit, (paths, versions), git_executable=git_executable
                )
            published = verified_input_tree(
                root,
                paths,
                revision=public_commit,
                verify_worktree=False,
                git_executable=git_executable,
            )
            if published.tree != tree.tree:
                raise BenchmarkSourceError(
                    "public commit does not contain the actual consumed inputs"
                )
    except (BenchmarkSourceError, OSError, ValueError, BenchmarkError) as error:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "exact consumed source is unavailable"
        ) from error
    return {
        "source_commit": public_commit,
        "source_tree": tree.tree,
        "source_object_format": tree.object_format,
        "source_input_paths": list(paths),
        **versions,
    }


def source_projection(binding: JsonObject) -> JsonObject:
    return {name: binding[name] for name in SOURCE_FIELDS}


def bound_source_environment(
    environment: Mapping[str, str],
    binding: JsonObject,
    *,
    source_binding_reference: JsonObject | None = None,
) -> dict[str, str]:
    """Existing transport carries independently verified identity, never establishes it."""
    result = dict(environment)
    for suffix, field in (("COMMIT", "source_commit"), ("TREE", "source_tree")):
        name = "KAMERTON_SOURCE_" + suffix
        expected = binding[field]
        if name in result and result[name] != expected:
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE", "caller source claim differs from verified input"
            )
        if expected is None:
            result.pop(name, None)
        else:
            result[name] = require_string(expected, "verified source identity")
    reference = _warm_source_reference(binding, source_binding_reference)
    supplied = result.get(SOURCE_BINDING_REFERENCE_VARIABLE)
    if supplied is not None and supplied != reference:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "caller warm source reference differs from retained input"
        )
    if reference is not None:
        result[SOURCE_BINDING_REFERENCE_VARIABLE] = reference
    return result


def _warm_source_reference(binding: JsonObject, reference: JsonObject | None) -> str | None:
    """Transport an already-materialized file_record, never source proof from locator text."""
    if reference is None:
        return None
    try:
        require_exact_fields(
            reference, frozenset({"path", "byte_count", "sha256"}), "warm source reference"
        )
        require_integer(reference["byte_count"], 1, MAXIMUM_JSON_BYTES, "warm source byte count")
        payload = canonical_json_bytes(source_projection(binding))
        if len(payload) > MAXIMUM_JSON_BYTES or reference != {
            "path": SOURCE_BINDING_ARTIFACT_PATH,
            "byte_count": len(payload),
            "sha256": sha256_bytes(payload),
        }:
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE",
                "warm source reference differs from captured source projection",
            )
    except (BenchmarkError, KeyError) as error:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "warm source reference is not its exact retained source input"
        ) from error
    return canonical_json_bytes(reference).decode("utf-8")


def verify_release_source(root: Path, engine_id: str, binding: JsonObject) -> None:
    """Release checking resolves actual published inputs; this does not authorize publication."""
    if binding.get("source_commit") is None:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "release source lacks its public commit")
    verify_source_binding(root, root, engine_id, binding)


def verify_source_binding(
    source_root: Path,
    _declaration_root: Path,
    engine_id: str,
    binding: JsonObject,
) -> None:
    """Resolve original Git source objects and enforce retained source-owned versions."""
    tree = require_string(binding.get("source_tree"), "source tree")
    expected_length = {"sha1": 40, "sha256": 64}.get(
        require_string(binding.get("source_object_format"), "source object format"),
    )
    if len(tree) != expected_length:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source object format and tree differ")
    try:
        # The source tree, not a current checkout or supplied metadata directory, owns this graph.
        paths, versions = _resolve_declared_source_inputs(
            source_root,
            engine_id,
            _DeclaredSourceOptions(
                source_tree=tree,
                evidence=(_declaration_root, binding),
                standalone_cpu=binding.get("standalone_cpu_build") is True,
            ),
        )
        require_consumed_versions(binding, versions)
        if binding.get("source_input_paths") != list(paths):
            raise BenchmarkError(
                "BENCH_ENGINE_SOURCE", "bound consumed paths differ from the builder"
            )
        verify_input_tree_object(source_root, tree, paths)
        commit = binding.get("source_commit")
        if commit is not None:
            public_commit = require_string(commit, "public source commit")
            _verify_commit_source_closure(source_root, engine_id, public_commit, (paths, versions))
            published = verified_input_tree(
                source_root,
                paths,
                revision=public_commit,
                verify_worktree=False,
            )
            if published.tree != tree:
                raise BenchmarkSourceError("public source commit and consumed tree differ")
    except (BenchmarkSourceError, OSError, ValueError, BenchmarkError) as error:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "bound source objects do not resolve"
        ) from error
