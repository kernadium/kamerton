"""Rust module/ownership edges, including separately audited exact shared Cargo host sources.

Positive ``test`` conjunctions exclude test-only dependency edges. Production imports and qualified
paths retain their declared roles; shared Cargo host imports require the recorded shared owner.
Unresolved, unsafe or undeclared files fail closed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..source_audit.source_audit_rust_lexical import mask_rust_non_code
from .architecture_edges_model import (
    KIND_ENGINE,
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    ROLE_COMPOSITION_ROOT,
    DependencyTarget,
    SourceEdge,
)
from .architecture_edges_rust_metadata import (
    CFG,
    USE,
    brace_depth,
    cargo_bin_roots,
    child_directory,
    expand_use_tree,
    overridden_module,
    path_override,
    requires_test,
    root_aliases,
)

_STANDARD_CRATES = frozenset({"alloc", "core", "proc_macro", "std", "test"})
_ROOT_FILES = ("lib.rs", "main.rs", "build.rs")
_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_ATTRIBUTE = re.compile(r"#\s*!?\s*\[")
_MODULE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?P<name>{_IDENTIFIER})\s*(?P<end>[;{{])"
)
_EXTERN_CRATE = re.compile(rf"(?<![A-Za-z0-9_])extern\s+crate\s+(?P<name>{_IDENTIFIER})")
_SOURCE_INCLUDE = re.compile(r"(?<![A-Za-z0-9_])include\s*!")


@dataclass(frozen=True, slots=True)
class RustCrate:
    crate_name: str
    import_name: str
    owner: str
    production_root: Path
    manifest_path: Path
    facade_role: str | None = None


@dataclass(frozen=True, slots=True)
class RustUnitSpec:
    """One recorded crate whose production module tree is audited."""

    crate: RustCrate
    module_roles: Mapping[str, str]
    fixed_role: str | None
    workspace: Mapping[str, RustCrate]
    external_crates: frozenset[str]
    root_aliases: Mapping[str, str]
    shared_build_sources: frozenset[Path] = frozenset()
    shared_test_sources: frozenset[Path] = frozenset()


@dataclass(frozen=True, slots=True)
class RustModuleFile:
    path: Path
    module_path: tuple[str, ...]
    test_only: bool
    unclassified_reason: str | None = None


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _item_end(masked: str, start: int) -> int:
    depth = 0
    for offset in range(start, len(masked)):
        character = masked[offset]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return offset + 1
        elif character == ";" and depth == 0:
            return offset + 1
    return len(masked)


def _skip_attributes(masked: str, offset: int) -> int:
    while True:
        while offset < len(masked) and masked[offset].isspace():
            offset += 1
        attribute = _ATTRIBUTE.match(masked, offset)
        if attribute is None:
            return offset
        closing = masked.find("]", attribute.end())
        offset = len(masked) if closing < 0 else closing + 1


def test_item_spans(masked: str) -> tuple[tuple[int, int], ...]:
    """Return item spans whose cfg predicate requires a positive ``test`` conjunct."""

    spans: list[tuple[int, int]] = []
    for attribute in CFG.finditer(masked):
        if not requires_test(attribute["predicate"]):
            continue
        start = _skip_attributes(masked, attribute.end())
        spans.append((attribute.start(), _item_end(masked, start)))
    return tuple(spans)


def _inside(spans: tuple[tuple[int, int], ...], offset: int) -> bool:
    return any(start <= offset < end for start, end in spans)


def rust_declared_modules(path: Path) -> Iterator[tuple[str, bool, str | None]]:
    """Read literal module declarations; consumers must separately authenticate resolved paths."""
    source = path.read_text(encoding="utf-8")
    masked = mask_rust_non_code(source)
    tests = test_item_spans(masked)
    for match in _MODULE.finditer(masked):
        if match.group("end") != ";" or brace_depth(masked, match.start()) != 0:
            continue
        override = path_override(source, masked, match.start())
        yield match.group("name"), _inside(tests, match.start()), override


def _module_file(directory: Path, name: str) -> Path | None:
    for candidate in (directory / f"{name}.rs", directory / name / "mod.rs"):
        if candidate.is_file():
            return candidate
    return None


def rust_module_files(
    production_root: Path,
    manifest: Path | None = None,
    shared_build_sources: frozenset[Path] = frozenset(),
    shared_test_sources: frozenset[Path] = frozenset(),
) -> tuple[RustModuleFile, ...]:
    """Walk every crate root through ``mod`` declarations, marking test-only subtrees.

    A ``mod`` whose file cannot be safely resolved and a source file
    outside the declared tree are returned with an ``unclassified_reason`` instead of a module path.
    """

    queue, problems = _root_module_files(production_root, manifest)
    seen: dict[Path, RustModuleFile] = {}
    while queue:
        current = queue.pop()
        if current.path in seen:
            previous = seen[current.path]
            if (current.module_path, current.test_only) != (
                previous.module_path,
                previous.test_only,
            ):
                problems.append(
                    RustModuleFile(current.path, (), False, "conflicting declared module owners")
                )
            continue
        seen[current.path] = current
        problems.extend(_included_source_problems(current))
        for name, test_only, override in rust_declared_modules(current.path):
            if (
                current.path == production_root / "build.rs"
                and override is not None
                and (current.path.parent / override).resolve() in shared_build_sources
            ):
                # Audited once under the recorded shared owner by the build-host unit.
                continue
            directory = (
                current.path.parent if not current.module_path else child_directory(current.path)
            )
            gated = current.test_only or test_only
            child = (
                _module_file(directory, name)
                if override is None
                else overridden_module(
                    current.path,
                    override,
                    production_root,
                    shared_test_sources if gated else frozenset(),
                )
            )
            if child is not None and (
                any(item.is_symlink() for item in (child, *child.parents))
                or (
                    not child.resolve().is_relative_to(production_root.resolve())
                    and (not gated or child.resolve() not in shared_test_sources)
                )
            ):
                child = None
            if child is None:
                reason = (
                    "an unresolved or unsafe #[path] module"
                    if override is not None
                    else f"an unresolved module {name}"
                )
                problems.append(RustModuleFile(current.path, current.module_path, False, reason))
            else:
                queue.append(RustModuleFile(child, (*current.module_path, name), gated))
    orphans = (
        RustModuleFile(path, (), False, "a source file outside the declared module tree")
        for path in sorted(production_root.rglob("*.rs"))
        if path not in seen
    )
    return (*sorted(seen.values(), key=lambda row: row.path), *problems, *orphans)


def _root_module_files(
    production_root: Path,
    manifest: Path | None,
) -> tuple[list[RustModuleFile], list[RustModuleFile]]:
    queue = [
        RustModuleFile(production_root / name, (), False)
        for name in _ROOT_FILES
        if (production_root / name).is_file()
    ]
    problems: list[RustModuleFile] = []
    for path in cargo_bin_roots(production_root, manifest or production_root.parent / "Cargo.toml"):
        if (
            not path.is_relative_to(production_root)
            or ".." in path.parts
            or not path.is_file()
            or any(item.is_symlink() for item in (path, *path.parents))
        ):
            problems.append(
                RustModuleFile(production_root, (), False, "unsafe or missing Cargo bin root")
            )
        else:
            queue.append(RustModuleFile(path, (), False))
    return queue, problems


def _included_source_problems(current: RustModuleFile) -> tuple[RustModuleFile, ...]:
    masked = mask_rust_non_code(current.path.read_text(encoding="utf-8"))
    test_spans = test_item_spans(masked)
    if not current.test_only and any(
        not _inside(test_spans, match.start()) for match in _SOURCE_INCLUDE.finditer(masked)
    ):
        # Macro-expanded production source must not bypass the #[path] ownership guard.
        return (
            RustModuleFile(
                current.path,
                current.module_path,
                False,
                "an unclassified production include! source",
            ),
        )
    return ()


def _inline_modules(
    masked: str, tests: tuple[tuple[int, int], ...]
) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (match.end() - 1, _item_end(masked, match.end() - 1), match.group("name"))
        for match in _MODULE.finditer(masked)
        if match.group("end") == "{" and not _inside(tests, match.start())
    )


def _scope(
    base: tuple[str, ...], inline: tuple[tuple[int, int, str], ...], offset: int
) -> tuple[str, ...]:
    names = tuple(name for start, end, name in inline if start <= offset < end)
    return (*base, *names)


class _RustPathClassifier:
    def __init__(self, spec: RustUnitSpec, declared: frozenset[str]) -> None:
        self.spec = spec
        self.declared_children = declared

    def extern_names(self) -> frozenset[str]:
        return (
            _STANDARD_CRATES
            | frozenset(self.spec.workspace)
            | self.spec.external_crates
            | {self.spec.crate.import_name}
        )

    def classify(
        self, segments: tuple[str, ...], scope: tuple[str, ...]
    ) -> DependencyTarget | None:
        first = segments[0]
        if first == "crate":
            return self._internal(segments[1:])
        if first in {"self", "super"}:
            index, module = 0, list(scope)
            while index < len(segments) and segments[index] == "super":
                module, index = module[:-1], index + 1
            if index < len(segments) and segments[index] == "self":
                index += 1
            return self._internal((*module, *segments[index:]))
        if first in self.extern_names():
            return self._extern(first, segments[1:])
        if first in self.declared_children:
            return self._internal((*scope, *segments))
        return None

    def _internal(
        self, absolute: tuple[str, ...], visited: frozenset[str] = frozenset()
    ) -> DependencyTarget:
        if self.spec.fixed_role is not None:
            return DependencyTarget(
                KIND_ROLE, f"crate::{'::'.join(absolute)}", self.spec.fixed_role
            )
        if not absolute:
            return DependencyTarget(KIND_ROLE, "crate", ROLE_COMPOSITION_ROOT)
        top = absolute[0]
        name = f"crate::{top}"
        if top in self.spec.root_aliases:
            return self._alias(absolute, visited)
        role = self.spec.module_roles.get(top)
        if role is not None:
            return DependencyTarget(KIND_ROLE, name, role)
        if (self.spec.crate.production_root / f"{top}.rs").is_file() or (
            self.spec.crate.production_root / top
        ).is_dir():
            return DependencyTarget(KIND_UNCLASSIFIED, name)
        return DependencyTarget(KIND_ROLE, name, ROLE_COMPOSITION_ROOT)

    def _alias(self, absolute: tuple[str, ...], visited: frozenset[str]) -> DependencyTarget:
        top = absolute[0]
        target = self.spec.root_aliases[top]
        if not target or top in visited:
            return DependencyTarget(KIND_UNCLASSIFIED, f"crate::{top}")
        parts = tuple(target.split("::"))
        if parts[0] in {"crate", self.spec.crate.import_name}:
            return self._internal((*parts[1:], *absolute[1:]), visited | {top})
        return self._extern(parts[0], (*parts[1:], *absolute[1:]), top)

    def _extern(
        self, name: str, rest: tuple[str, ...], alias: str | None = None
    ) -> DependencyTarget:
        if name == self.spec.crate.import_name:
            return self._internal(rest)
        if name in _STANDARD_CRATES:
            return DependencyTarget(KIND_STANDARD_LIBRARY, name)
        crate = self.spec.workspace.get(name)
        if crate is None:
            return DependencyTarget(KIND_EXTERNAL, name)
        if crate.owner != "shared":
            return DependencyTarget(KIND_ENGINE, name)
        role = self.spec.module_roles.get(alias) if alias else None
        role = crate.facade_role or role or _crate_role(self.spec, name)
        if role is not None:
            return DependencyTarget(KIND_ROLE, name, role)
        return DependencyTarget(KIND_SHARED, name, name)


def _crate_role(spec: RustUnitSpec, import_name: str) -> str | None:
    for alias, target in spec.root_aliases.items():
        if target == import_name and alias in spec.module_roles:
            return spec.module_roles[alias]
    return None


def rust_root_aliases(production_root: Path) -> dict[str, str]:
    """Explicit crate-root aliases retain their defining module or external crate owner."""

    root = production_root / "lib.rs"
    if not root.is_file():
        return {}
    masked = mask_rust_non_code(root.read_text(encoding="utf-8"))
    return root_aliases(production_root, test_item_spans(masked))


def _qualified_paths(masked: str, externs: frozenset[str]) -> Iterator[tuple[int, tuple[str, ...]]]:
    roots = "|".join(sorted({"crate", "super", "self", *externs}))
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_:])(?:::\s*)?(?P<path>(?:{roots})(?:\s*::\s*{_IDENTIFIER})+)"
    )
    for match in pattern.finditer(masked):
        segments = tuple(part.strip() for part in match.group("path").split("::"))
        yield match.start(), segments


def _use_ranges(masked: str) -> Iterator[tuple[int, int, str]]:
    for match in USE.finditer(masked):
        yield match.start(), match.end(), match.group("tree")


def _file_paths(
    masked: str, classifier: _RustPathClassifier
) -> Iterator[tuple[int, tuple[str, ...]]]:
    blanked = list(masked)
    for start, end, tree in _use_ranges(masked):
        for leaf in expand_use_tree(tree):
            path = leaf.removeprefix("::").partition(" as ")[0].strip()
            segments = tuple(part for part in path.split("::") if part and part != "*")
            if segments:
                yield start, segments
        blanked[start:end] = [" "] * (end - start)
    for match in _EXTERN_CRATE.finditer(masked):
        yield match.start(), (match.group("name"),)
    yield from _qualified_paths("".join(blanked), classifier.extern_names())


def rust_file_edges(
    spec: RustUnitSpec, module_file: RustModuleFile, role: str, repository_root: Path
) -> Iterator[SourceEdge]:
    """Yield every classified production dependency edge of one module file."""

    masked = mask_rust_non_code(module_file.path.read_text(encoding="utf-8"))
    tests = test_item_spans(masked)
    declared = frozenset(name for name, _test, _path in rust_declared_modules(module_file.path))
    classifier = _RustPathClassifier(spec, declared)
    inline = _inline_modules(masked, tests)
    relative = module_file.path.relative_to(repository_root).as_posix()
    seen: set[tuple[int, DependencyTarget]] = set()
    for offset, segments in _file_paths(masked, classifier):
        if _inside(tests, offset):
            continue
        target = classifier.classify(segments, _scope(module_file.module_path, inline, offset))
        key = (_line(masked, offset), target) if target is not None else None
        if key is None or key in seen:
            continue
        seen.add(key)
        yield SourceEdge(relative, key[0], role, key[1])


__all__ = [
    "RustCrate",
    "RustModuleFile",
    "RustUnitSpec",
    "rust_declared_modules",
    "rust_file_edges",
    "rust_module_files",
    "rust_root_aliases",
    "test_item_spans",
]
