"""Mojo shipping-input closure and folder-level consumed-source validation.

Shared between the Mojo build-metadata adapter and the benchmark harness so both
enforce the exact same closed-world folder ownership on live checkouts and on
immutable Git tree replays.
"""

from __future__ import annotations

import importlib
import posixpath
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import cast

from .source_inputs import SourceInputError, input_tree_file, input_tree_paths

MOJO_ENTRY = "src/mojo/kamerton-engine-mojo.mojo"
MOJO_PACKAGE_PREFIX = "src/mojo/"
MOJO_PACKAGE_ROOT = "src/mojo/kamerton_mojo"
MOJO_LAYOUT_ROOT = "src/mojo"
MOJO_NATIVE_FOLDER = "src/mojo/native"
MOJO_FORMATTER_WORKSPACE = "src/rust/Cargo.toml"
MOJO_VERSION_PATH = "spec/assets/consumed-versions.json"
MOJO_PRIMITIVE_INPUTS = (
    "tools/test-harness/src/kamerton_smoke/__init__.py",
    "tools/test-harness/src/kamerton_smoke/input_ownership.py",
    "tools/test-harness/src/kamerton_smoke/mojo_source_inputs.py",
    "tools/test-harness/src/kamerton_smoke/source_inputs.py",
)
MOJO_STANDALONE_RECIPE_MODULE = "tools/test-harness/src/kamerton_smoke/mojo_standalone_recipe.py"
MOJO_NATIVE_SOURCES = (
    "src/mojo/native/embedded_build_inputs.c",
    "src/mojo/native/max_gpu_link_transport.c",
    "src/mojo/native/max_gpu_query_transport.c",
    "src/mojo/native/posix_artifacts.c",
)
MOJO_STANDALONE_CPU_NATIVE_SOURCES = (
    "src/mojo/native/embedded_build_inputs.c",
    "src/mojo/native/max_gpu_link_transport.c",
    "src/mojo/native/max_gpu_query_transport_cpu_only.c",
    "src/mojo/native/posix_artifacts.c",
)
_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.MULTILINE)
_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"\n]+)"', re.MULTILINE)
_LEGACY_FOLDER_DECLARATION_FIELDS = frozenset(
    {"formatter_workspace", "source_folders", "static_paths", "version_keys", "versions_path"}
)
_FOLDER_DECLARATION_FIELDS = _LEGACY_FOLDER_DECLARATION_FIELDS | frozenset(
    {"standalone_cpu_static_paths"}
)


@dataclass(frozen=True, slots=True)
class _SourceReader:
    root: Path
    source_tree: str | None = None
    git_executable: Path | None = None
    tree_files: frozenset[str] | None = None

    def exists(self, relative: str) -> bool:
        _canonical_relative(relative)
        if self.source_tree is not None:
            return self.tree_files is not None and relative in self.tree_files
        candidate = self.root / relative
        return candidate.is_file() and candidate.resolve() == candidate.absolute()

    def read_text(self, relative: str) -> str:
        _canonical_relative(relative)
        if self.source_tree is not None:
            payload = input_tree_file(
                self.root, self.source_tree, relative, git_executable=self.git_executable
            )
            return payload.decode("utf-8")
        return _regular_file(self.root, relative).read_text(encoding="utf-8")

    def require_file(self, relative: str) -> None:
        _canonical_relative(relative)
        if self.source_tree is not None:
            if self.tree_files is None or relative not in self.tree_files:
                raise SourceInputError(f"consumed input is absent from Git tree: {relative}")
            return
        _ = _regular_file(self.root, relative)


def _canonical_relative(path: str) -> PurePosixPath:
    parsed = PurePosixPath(path)
    if (
        not path
        or parsed.is_absolute()
        or ".." in parsed.parts
        or parsed.as_posix() != path
        or any(character in path for character in ("\0", "\n", "\r", "\\"))
    ):
        raise ValueError(f"noncanonical consumed input path: {path}")
    return parsed


def _regular_file(root: Path, path: str) -> Path:
    _canonical_relative(path)
    result = root / path
    if result.resolve(strict=True) != result.absolute() or not result.is_file():
        raise ValueError(f"consumed input is missing, not regular, or traverses a symlink: {path}")
    return result


def _reader(root: Path, source_tree: str | None, git_executable: Path | None) -> _SourceReader:
    resolved = root.resolve(strict=True)
    if source_tree is None:
        return _SourceReader(resolved)
    entries = frozenset(input_tree_paths(resolved, source_tree, git_executable=git_executable))
    return _SourceReader(resolved, source_tree, git_executable, entries)


def _mojo_imports(reader: _SourceReader) -> set[str]:
    """Resolve the shipping entry's tracked Mojo imports and package initializers."""
    pending = [MOJO_ENTRY]
    inputs: set[str] = set()
    while pending:
        path = pending.pop()
        if path in inputs:
            continue
        source = reader.read_text(path)
        inputs.add(path)
        for match in _IMPORT.finditer(source):
            module = match.group(1) or match.group(2)
            if module.startswith("."):
                raise ValueError("unresolved relative Mojo build import")
            parts = module.split(".")
            if parts[0] != "kamerton_mojo":
                continue
            pending.extend(
                MOJO_PACKAGE_PREFIX + "/".join(parts[:count]) + "/__init__.mojo"
                for count in range(1, len(parts))
            )
            stem = MOJO_PACKAGE_PREFIX + "/".join(parts)
            candidates = [stem + ".mojo", stem + "/__init__.mojo"]
            found = [candidate for candidate in candidates if reader.exists(candidate)]
            if len(found) != 1:
                raise ValueError("ambiguous or missing Mojo source import: " + module)
            pending.extend(found)
    return inputs


def _native_includes(
    reader: _SourceReader, sources: Sequence[str] = MOJO_NATIVE_SOURCES
) -> set[str]:
    inputs: set[str] = set()
    pending = list(sources)
    while pending:
        path = pending.pop()
        if path in inputs:
            continue
        source = reader.read_text(path)
        inputs.add(path)
        parent = PurePosixPath(path).parent.as_posix()
        for name in _INCLUDE.findall(source):
            resolved = posixpath.normpath(posixpath.join(parent, name))
            pending.append(resolved)
    return inputs


def mojo_formatter_inputs(
    root: Path,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> set[str]:
    """Resolve the Cargo workspace manifests linked by the Mojo formatter staticlib."""
    reader = _reader(root, source_tree, git_executable)
    return _formatter_inputs_from_reader(reader)


def _formatter_inputs_from_reader(reader: _SourceReader) -> set[str]:
    workspace = tomllib.loads(reader.read_text(MOJO_FORMATTER_WORKSPACE))
    members = workspace["workspace"]["members"]
    if not isinstance(members, list) or any(not isinstance(member, str) for member in members):
        raise ValueError("unresolved Cargo workspace members")
    inputs = {
        MOJO_FORMATTER_WORKSPACE,
        "src/rust/Cargo.lock",
        "src/rust/.cargo/config.toml",
        "src/rust/rust-toolchain.toml",
        "src/rust/ryu-js-ffi/src/lib.rs",
    }
    for member in members:
        if any(character in member for character in "*?["):
            raise ValueError("unresolved Cargo workspace member glob")
        inputs.add((PurePosixPath("src/rust") / member / "Cargo.toml").as_posix())
    for patches in workspace.get("patch", {}).values():
        for declaration in patches.values():
            if "path" in declaration:
                patched = posixpath.normpath(
                    posixpath.join("src/rust", str(declaration["path"]), "Cargo.toml")
                )
                inputs.add(patched)
    for path in inputs:
        reader.require_file(path)
    return inputs


def verify_mojo_shipping_recipe(
    root: Path,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> None:
    """Fail closed if the configured shipping entry or linked input set changes."""
    reader = _reader(root, source_tree, git_executable)
    _verify_recipe_from_reader(reader)


def _verify_recipe_from_reader(reader: _SourceReader) -> None:
    makefile = reader.read_text("src/mojo/Makefile")
    gates = reader.read_text("src/mojo/quality-gates.mk")
    required = (
        "MOJO_IMPORT_ROOT := src/mojo",
        "FORMATTER_SHIM_MANIFEST := src/rust/ryu-js-ffi/Cargo.toml",
        "NATIVE_ARTIFACT_OBJECT := build/mojo/posix_artifacts.o",
        "MAX_QUERY_TRANSPORT_OBJECT := build/mojo/max_gpu_query_transport.o",
        "MAX_LINK_TRANSPORT_OBJECT := build/mojo/max_gpu_link_transport.o",
    )
    if any(line not in makefile.splitlines() for line in required):
        raise ValueError("unresolved Mojo shipping build configuration")
    match = re.search(r"^build-mojo-engine:((?:[^\n\\]|\\\n)*)\n", gates, re.MULTILINE)
    expected = (
        "verify-max-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) "
        "$(MAX_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT) mojo-shipping-build-inputs"
        " build-max-current-object-decode-control"
    )
    if match is None or " ".join(match.group(1).replace("\\\n", " ").split()) != expected:
        raise ValueError("unresolved Mojo shipping link input set")
    recipe = gates[gates.index("build-mojo-engine:") :].split("\n\n", 1)[0]
    if re.findall(r"\bsrc/[^\s\\]+", recipe) != ["src/rust", MOJO_ENTRY]:
        raise ValueError("unresolved Mojo shipping entry input")


def verify_mojo_standalone_cpu_recipe(
    root: Path,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> None:
    """Fail closed if the standalone CPU Mojo recipe drifts from its isolated CPU-only inputs."""
    reader = _reader(root, source_tree, git_executable)
    module = importlib.import_module("kamerton_smoke.mojo_standalone_recipe")
    module.verify_standalone_cpu_recipe_from_reader(reader, MOJO_ENTRY)


def _collect_shipping_inputs(
    reader: _SourceReader,
    formatter: frozenset[str],
    *,
    receipt: str | None = None,
    standalone_cpu: bool = False,
) -> tuple[str, ...]:
    extra_primitives: tuple[str, ...] = ()
    if standalone_cpu:
        if receipt is not None:
            raise ValueError("standalone CPU Mojo build cannot embed a compiled-route receipt")
        module = importlib.import_module("kamerton_smoke.mojo_standalone_recipe")
        module.verify_standalone_cpu_recipe_from_reader(reader, MOJO_ENTRY)
        extra_primitives = (MOJO_STANDALONE_RECIPE_MODULE,)
        native_sources = MOJO_STANDALONE_CPU_NATIVE_SOURCES
    else:
        _verify_recipe_from_reader(reader)
        native_sources = MOJO_NATIVE_SOURCES
    inputs = {
        "src/mojo/Makefile",
        "src/mojo/quality-gates.mk",
        "tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py",
        "spec/mojo-package-layout.json",
        "spec/quality-gates.json",
        "spec/engines.json",
        MOJO_VERSION_PATH,
        *MOJO_PRIMITIVE_INPUTS,
        *extra_primitives,
        *_mojo_imports(reader),
        *_native_includes(reader, native_sources),
        *formatter,
    }
    if receipt is not None:
        reader.require_file(receipt)
        inputs.add(receipt)
    return tuple(sorted(inputs, key=lambda path: path.encode("utf-8")))


def mojo_shipping_inputs(
    root: Path,
    *,
    receipt: str | None = None,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Compute the exact shipping build input closure for Mojo live or from a Git tree."""
    reader = _reader(root, source_tree, git_executable)
    formatter = frozenset(_formatter_inputs_from_reader(reader))
    return _collect_shipping_inputs(reader, formatter, receipt=receipt)


def mojo_standalone_cpu_inputs(
    root: Path,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Compute the exact standalone CPU-only Mojo build input closure (never a shipping receipt)."""
    reader = _reader(root, source_tree, git_executable)
    formatter = frozenset(_formatter_inputs_from_reader(reader))
    return _collect_shipping_inputs(reader, formatter, standalone_cpu=True)


def _declared_layout_mojo_folders(layout: Mapping[str, object]) -> set[str] | None:
    engines = layout.get("engines")
    if not isinstance(engines, list):
        return None
    folders: set[str] = set()
    for engine in engines:
        if not isinstance(engine, dict) or engine.get("engine_id") != "mojo":
            continue
        for facade in cast(list[Mapping[str, object]], engine.get("facade_paths", [])):
            for path in cast(list[str], facade.get("paths", [])):
                folders.add(path)
    for shared in cast(list[Mapping[str, object]], layout.get("shared_packages", [])):
        shared_path = shared.get("path")
        if isinstance(shared_path, str):
            folders.add(shared_path)
    return folders


def _check_folder_on_disk(root: Path, parsed: PurePosixPath, value: str) -> None:
    candidate = root / parsed
    if candidate.is_symlink() or root.resolve() not in candidate.resolve().parents:
        raise ValueError(f"Mojo folder path escapes repository: {value}")
    if candidate.exists() and candidate.is_file():
        raise ValueError(f"Mojo folder path must be a production directory: {value}")


def validate_mojo_folder_path(
    value: object,
    *,
    root: Path | None = None,
    allow_native: bool = False,
    layout_root: str = MOJO_LAYOUT_ROOT,
    package_root: str = MOJO_PACKAGE_ROOT,
) -> PurePosixPath:
    """Validate one Mojo production folder declaration against bare roots and test paths."""
    if not isinstance(value, str):
        raise ValueError("Mojo folder path is not a string")
    parsed = _canonical_relative(value)
    layout_prefix = layout_root.rstrip("/")
    package_prefix = package_root.rstrip("/")
    if value in {layout_prefix, package_prefix} or not value.startswith(layout_prefix + "/"):
        raise ValueError(f"Mojo folder path is invalid or too broad: {value}")
    relative = parsed.relative_to(PurePosixPath(layout_prefix))
    if relative.parts[0] == "tests" or parsed.suffix in {".mojo", ".c", ".h"}:
        raise ValueError(f"Mojo folder path must be a production directory: {value}")
    if root is not None:
        _check_folder_on_disk(root, parsed, value)
    if allow_native and value == f"{layout_prefix}/native":
        return parsed
    if not value.startswith(package_prefix + "/"):
        raise ValueError(f"Mojo folder path must sit inside package root: {value}")
    return parsed


def declared_mojo_source_folders(
    layout: Mapping[str, object], *, root: Path | None = None
) -> tuple[str, ...]:
    """Validate closed-world folder roots declared in consumed_inputs.mojo.source_folders."""
    consumed = layout.get("consumed_inputs")
    declared = consumed.get("mojo") if isinstance(consumed, dict) else None
    raw = declared.get("source_folders") if isinstance(declared, dict) else None
    if not isinstance(raw, list) or not raw or any(not isinstance(item, str) for item in raw):
        raise ValueError("Mojo source_folders must be a nonempty string list")
    folders = tuple(cast(list[str], raw))
    if folders != tuple(sorted(set(folders), key=lambda item: item.encode("utf-8"))):
        raise ValueError("Mojo source_folders must be bytewise sorted and unique")
    layout_folders = _declared_layout_mojo_folders(layout)
    for folder in folders:
        validate_mojo_folder_path(folder, root=root, allow_native=True)
        if folder == MOJO_NATIVE_FOLDER:
            continue
        if layout_folders is not None and folder not in layout_folders:
            raise ValueError(
                f"Mojo source folder is not a declared facade or shared root: {folder}"
            )
    return folders


def _is_owned_by_folder(path: str, folders: Sequence[str]) -> bool:
    for folder in folders:
        if not path.startswith(folder + "/"):
            continue
        suffix = PurePosixPath(path).suffix
        if folder == MOJO_NATIVE_FOLDER:
            return suffix in {".c", ".h"}
        return suffix == ".mojo"
    return False


def _validate_static_paths(
    raw_static: object, folders: Sequence[str], *, field_name: str = "static_paths"
) -> frozenset[str]:
    if (
        not isinstance(raw_static, list)
        or not raw_static
        or any(not isinstance(item, str) for item in raw_static)
    ):
        raise ValueError(f"Mojo {field_name} must be a nonempty string list")
    static_paths = tuple(cast(list[str], raw_static))
    if static_paths != tuple(sorted(set(static_paths), key=lambda item: item.encode("utf-8"))):
        raise ValueError(f"Mojo {field_name} must be bytewise sorted and unique")
    for path in static_paths:
        _canonical_relative(path)
        if any(path.startswith(folder + "/") for folder in folders):
            raise ValueError(f"Mojo {field_name} must not enumerate folder-owned file: {path}")
    return frozenset(static_paths)


def _expected_static_paths(
    declared: Mapping[str, object], folders: Sequence[str], scope: MojoConsumedInputScope
) -> frozenset[str]:
    static_set = _validate_static_paths(declared["static_paths"], folders)
    if not scope.require_standalone_static:
        return static_set
    standalone_set = _validate_static_paths(
        declared["standalone_cpu_static_paths"], folders, field_name="standalone_cpu_static_paths"
    )
    if standalone_set != frozenset({MOJO_STANDALONE_RECIPE_MODULE}):
        raise ValueError(
            "Mojo standalone_cpu_static_paths must name only the standalone CPU recipe module"
        )
    if static_set & standalone_set:
        raise ValueError("Mojo standalone_cpu_static_paths must not duplicate static_paths")
    return static_set | standalone_set if scope.standalone_cpu else static_set


def _formatter_closure_set(
    root: Path, baseline: tuple[str, ...], formatter_paths: frozenset[str] | None
) -> frozenset[str]:
    if formatter_paths is not None:
        return formatter_paths
    if any(path.startswith(("src/rust/", "vendor/")) for path in baseline):
        return frozenset(mojo_formatter_inputs(root))
    return frozenset()


@dataclass(frozen=True, slots=True, kw_only=True)
class MojoConsumedInputScope:
    """Explicit route and bound-tree declaration rule for Mojo consumed-input validation."""

    standalone_cpu: bool
    require_standalone_static: bool
    expected_versions: Mapping[str, object] | None = None
    formatter_paths: frozenset[str] | None = None


def _require_standalone_allowed(scope: MojoConsumedInputScope) -> None:
    if scope.standalone_cpu and not scope.require_standalone_static:
        raise ValueError(
            "standalone CPU Mojo inputs are not declared by this tree's quality registry"
        )


def validate_mojo_consumed_inputs(
    root: Path,
    layout: Mapping[str, object],
    baseline: Sequence[str],
    *,
    scope: MojoConsumedInputScope,
) -> None:
    """Validate shipping or standalone CPU inputs against folder-level Mojo ownership."""
    _require_standalone_allowed(scope)
    consumed = layout.get("consumed_inputs")
    declared = consumed.get("mojo") if isinstance(consumed, dict) else None
    if not isinstance(declared, dict):
        raise ValueError("Mojo consumed_inputs declaration is missing")
    if scope.expected_versions is not None and any(
        declared.get(key) != value for key, value in scope.expected_versions.items()
    ):
        raise ValueError("Mojo consumed-version declaration differs from actual build meanings")
    baseline_tuple = tuple(baseline)
    expected_fields = (
        _FOLDER_DECLARATION_FIELDS
        if scope.require_standalone_static
        else _LEGACY_FOLDER_DECLARATION_FIELDS
    )
    if frozenset(declared) != expected_fields:
        raise ValueError("Mojo consumed-version declaration differs from actual build meanings")
    if declared["formatter_workspace"] != MOJO_FORMATTER_WORKSPACE:
        raise ValueError("Mojo formatter workspace differs from shipping build")
    folders = declared_mojo_source_folders(layout, root=root)
    static_set = _expected_static_paths(declared, folders, scope)
    missing_static = sorted(static_set - frozenset(baseline_tuple))
    if missing_static:
        raise ValueError(
            "Mojo declaration differs from actual shipping build inputs; missing static: "
            + ", ".join(missing_static)
        )
    formatter_set = _formatter_closure_set(root, baseline_tuple, scope.formatter_paths)
    outside = [
        path
        for path in baseline_tuple
        if path not in static_set
        and path not in formatter_set
        and not _is_owned_by_folder(path, folders)
    ]
    if outside:
        raise ValueError(
            "Mojo declaration differs from actual shipping build inputs; outside declared "
            "folder ownership: " + ", ".join(outside)
        )


def mojo_project_inputs(
    root: Path,
    layout: Mapping[str, object],
    *,
    scope: MojoConsumedInputScope,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Compute and authenticate the Mojo shipping or standalone CPU closure for source_binding."""
    _require_standalone_allowed(scope)
    reader = _reader(root, source_tree, git_executable)
    formatter = frozenset(_formatter_inputs_from_reader(reader))
    baseline = _collect_shipping_inputs(reader, formatter, standalone_cpu=scope.standalone_cpu)
    validate_mojo_consumed_inputs(
        root, layout, baseline, scope=replace(scope, formatter_paths=formatter)
    )
    return baseline
