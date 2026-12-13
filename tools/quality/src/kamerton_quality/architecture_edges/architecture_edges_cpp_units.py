"""Recorded C++ production include edges for the existing ARCH-001 audit.

Every literal direct include is resolved against recorded production roots. Macro includes,
unmapped sources and unresolved quoted local headers fail closed. Comment and string masking
reuses the existing C++ source scanner; no build, preprocessing or coverage logic is changed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_smoke.native_probe_inputs import (
    DECLARATION,
    SOURCE_IDENTITY_HEADER,
    SOURCE_IDENTITY_TEMPLATE,
)

from ..gate_registry import load_json_object
from ..manual_core.manual_core_optimizer_device_cpp import _without_comments_and_literals
from ..source_ownership.source_ownership_roots import (
    CPP_SOURCE_SUFFIXES,
    HARDWARE_LIMITS_COMPONENT_ID,
    HARDWARE_LIMITS_PRODUCTION_SCOPES,
    hardware_limits_selected,
    hardware_limits_source_paths,
)
from .architecture_edges_model import (
    KIND_ENGINE,
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    ROLE_BACKEND_ADAPTER,
    RULE_FORBIDDEN,
    SHARED_ROLE_PREFIX,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
    SharedPackage,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_units import (
    LayoutInput,
    UnitAudit,
    migration_families,
    relative_path,
    unclassified_file,
)

_SCHEMA = "kamerton.cpp-package-layout/v1"
_DIRECTIVE = re.compile(r"^\s*#\s*include\b")
_INCLUDE = re.compile(r'^\s*#\s*include\s*(?P<quote>[<"])(?P<header>[^>"]+)[>"]')
_STANDARD_HEADERS = frozenset(
    [
        "algorithm",
        "any",
        "array",
        "atomic",
        "barrier",
        "bit",
        "bitset",
        "cassert",
        "cctype",
        "cerrno",
        "cfenv",
        "cfloat",
        "charconv",
        "chrono",
        "cinttypes",
        "climits",
        "clocale",
        "cmath",
        "codecvt",
        "compare",
        "complex",
        "concepts",
        "condition_variable",
        "coroutine",
        "csetjmp",
        "csignal",
        "cstdarg",
        "cstddef",
        "cstdint",
        "cstdio",
        "cstdlib",
        "cstring",
        "ctime",
        "cuchar",
        "cwchar",
        "cwctype",
        "deque",
        "exception",
        "execution",
        "expected",
        "filesystem",
        "flat_map",
        "flat_set",
        "format",
        "forward_list",
        "fstream",
        "functional",
        "future",
        "generator",
        "initializer_list",
        "iomanip",
        "ios",
        "iosfwd",
        "iostream",
        "istream",
        "iterator",
        "latch",
        "limits",
        "list",
        "map",
        "mdspan",
        "memory",
        "memory_resource",
        "mutex",
        "new",
        "numbers",
        "numeric",
        "optional",
        "ostream",
        "print",
        "queue",
        "random",
        "ranges",
        "ratio",
        "regex",
        "scoped_allocator",
        "semaphore",
        "set",
        "shared_mutex",
        "source_location",
        "span",
        "spanstream",
        "sstream",
        "stack",
        "stacktrace",
        "stdexcept",
        "stop_token",
        "streambuf",
        "string",
        "string_view",
        "strstream",
        "syncstream",
        "system_error",
        "thread",
        "tuple",
        "type_traits",
        "typeindex",
        "typeinfo",
        "unordered_map",
        "unordered_set",
        "utility",
        "valarray",
        "variant",
        "vector",
        "version",
        "assert.h",
        "ctype.h",
        "errno.h",
        "fenv.h",
        "float.h",
        "inttypes.h",
        "limits.h",
        "locale.h",
        "math.h",
        "setjmp.h",
        "signal.h",
        "stdarg.h",
        "stdbool.h",
        "stddef.h",
        "stdint.h",
        "stdio.h",
        "stdlib.h",
        "string.h",
        "time.h",
        "uchar.h",
        "wchar.h",
        "wctype.h",
    ]
)


@dataclass(frozen=True, slots=True)
class _Package:
    name: str
    engine_id: str | None
    roots: tuple[Path, ...]
    role_paths: tuple[tuple[Path, str], ...]

    def role_of(self, path: Path) -> str | None:
        for root, role in self.role_paths:
            if path == root or root in path.parents:
                return role
        return None


@dataclass(frozen=True, slots=True)
class _Family:
    layout: LayoutInput
    packages: tuple[_Package, ...]
    include_roots: tuple[Path, ...]


def _packages(layout: LayoutInput) -> tuple[_Package, ...]:
    root = layout.repository_root
    packages: list[_Package] = []
    for engine in cast(list[Mapping[str, object]], layout.document["engines"]):
        engine_id = cast(str, engine["engine_id"])
        package = cast(Mapping[str, object], engine["package"])
        roles = [
            (root / path, cast(str, row["facade_id"]))
            for row in cast(list[Mapping[str, object]], engine["facade_paths"])
            for path in cast(list[str], row["paths"])
        ]
        roles.extend(
            (root / path, ROLE_BACKEND_ADAPTER)
            for path in cast(list[str], engine.get("backend_adapter_paths", []))
        )
        packages.append(
            _Package(
                engine_id,
                engine_id,
                tuple(root / path for path in cast(list[str], package["production_roots"])),
                tuple(sorted(roles, key=lambda row: len(row[0].parts), reverse=True)),
            )
        )
    for row in cast(list[Mapping[str, str]], layout.document.get("shared_packages", [])):
        path = root / row["path"]
        packages.append(
            _Package(path.name, None, (path,), ((path, f"{SHARED_ROLE_PREFIX}{path.name}"),))
        )
    if hardware_limits_selected(root):
        scopes = tuple(root / path for path in HARDWARE_LIMITS_PRODUCTION_SCOPES)
        packages.append(
            _Package(
                HARDWARE_LIMITS_COMPONENT_ID,
                None,
                scopes,
                tuple(
                    (path, f"{SHARED_ROLE_PREFIX}{HARDWARE_LIMITS_COMPONENT_ID}") for path in scopes
                ),
            )
        )
    return tuple(packages)


def _include_roots(packages: tuple[_Package, ...]) -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            candidate
            for package in packages
            for root in package.roots
            for candidate in (
                (root.parent,) if root.is_file() else (root, root / "include", root / "source")
            )
            if candidate.is_dir()
        )
    )


def _target(
    family: _Family,
    path: Path,
    header: str,
    quote: str,
    own: _Package,
) -> DependencyTarget:
    candidates = [
        candidate.resolve()
        for root in (path.parent, *family.include_roots)
        if (candidate := root / header).is_file() and not candidate.is_symlink()
    ]
    resolved = set(candidates)
    generated = _generated_template(family, own)
    if header == SOURCE_IDENTITY_HEADER and path == (
        family.layout.repository_root / SOURCE_IDENTITY_TEMPLATE
    ).with_name("source_identity.cpp"):
        if generated is not None and not resolved:
            return DependencyTarget(KIND_SHARED, header, HARDWARE_LIMITS_COMPONENT_ID)
        return DependencyTarget(KIND_UNCLASSIFIED, header)
    if len(resolved) > 1:
        return DependencyTarget(KIND_UNCLASSIFIED, header)
    if resolved:
        return _resolved_target(family, next(iter(resolved)), own, header)
    if quote == "<":
        kind = KIND_STANDARD_LIBRARY if header in _STANDARD_HEADERS else KIND_EXTERNAL
        return DependencyTarget(kind, header)
    return DependencyTarget(KIND_UNCLASSIFIED, header)


def _generated_template(family: _Family, own: _Package) -> Path | None:
    """Resolve only the native producer's declared private header to its actual input."""
    if own.name != HARDWARE_LIMITS_COMPONENT_ID:
        return None
    root = family.layout.repository_root
    template = root / SOURCE_IDENTITY_TEMPLATE
    declaration = root / DECLARATION
    if any(path.is_symlink() or not path.is_file() for path in (template, declaration)):
        return None
    profiles = load_json_object(declaration)
    if not profiles or any(
        not isinstance(profile, dict)
        or not isinstance(profile.get("paths"), list)
        or SOURCE_IDENTITY_TEMPLATE not in profile.get("paths", [])
        for profile in profiles.values()
    ):
        return None
    return template


def _resolved_target(
    family: _Family, target_path: Path, own: _Package, header: str
) -> DependencyTarget:
    for package in family.packages:
        role = package.role_of(target_path)
        if role is None:
            continue
        if package.engine_id is None:
            return DependencyTarget(KIND_SHARED, header, package.name)
        kind = KIND_ENGINE if package.engine_id != own.engine_id else KIND_ROLE
        return DependencyTarget(kind, header, role)
    return DependencyTarget(KIND_UNCLASSIFIED, header)


def _file_edges(
    family: _Family,
    package: _Package,
    path: Path,
    role: str,
) -> Iterator[SourceEdge]:
    source = path.read_text(encoding="utf-8")
    masked = _without_comments_and_literals(source)
    original_lines = source.splitlines()
    for number, line in enumerate(masked.splitlines(), start=1):
        if _DIRECTIVE.match(line) is None:
            continue
        match = _INCLUDE.match(original_lines[number - 1])
        target = (
            DependencyTarget(KIND_UNCLASSIFIED, "macro or malformed include")
            if match is None
            else _target(family, path, match["header"], match["quote"], package)
        )
        yield SourceEdge(relative_path(family.layout.repository_root, path), number, role, target)


def _shared_packages(packages: tuple[_Package, ...], consumer: str) -> dict[str, SharedPackage]:
    engine_ids = frozenset(
        package.engine_id for package in packages if package.engine_id is not None
    )
    shared = {
        package.name: SharedPackage(
            package.name,
            runner_only_engine_ids=engine_ids if package.name == "runner" else None,
        )
        for package in packages
        if package.engine_id is None and package.name != HARDWARE_LIMITS_COMPONENT_ID
    }
    if consumer == "runner":
        shared = {name: row for name, row in shared.items() if name in {"contracts", "artifacts"}}
        shared["runner"] = SharedPackage("runner")
    elif consumer == HARDWARE_LIMITS_COMPONENT_ID:
        shared = {name: row for name, row in shared.items() if name == "cryptography"}
        shared[consumer] = SharedPackage(consumer)
    return shared


def _runner_external_findings(edges: list[SourceEdge]) -> Iterator[EdgeFinding]:
    for edge in edges:
        if edge.target.kind == KIND_EXTERNAL:
            yield EdgeFinding(
                RULE_FORBIDDEN,
                edge.path,
                edge.line,
                "C++ family runner may import only standard-library, artifacts and contracts",
                edge.source_role,
                edge.target,
            )


def audit_cpp_layout(layout: LayoutInput) -> Iterator[UnitAudit]:
    """Audit every registered C++ engine and its recorded backend-free shared packages."""

    if layout.document.get("schema") != _SCHEMA:
        raise ArchitectureEdgeError(f"{layout.layout_path} schema is not supported")
    packages = _packages(layout)
    include_roots = _include_roots(packages)
    family = _Family(layout, packages, include_roots)
    for package in packages:
        if package.engine_id is not None and package.engine_id not in layout.registered:
            continue
        files = sorted(
            {
                path
                for root in package.roots
                for path in ((root,) if root.is_file() else root.rglob("*"))
                if path.is_file() and not path.is_symlink() and path.suffix in CPP_SOURCE_SUFFIXES
            }
        )
        unit_shared = _shared_packages(packages, package.name)
        if package.name == HARDWARE_LIMITS_COMPONENT_ID:
            files = list(hardware_limits_source_paths(layout.repository_root)[0])
            template = _generated_template(family, package)
            if template is not None:
                files.append(template)
        edges: list[SourceEdge] = []
        findings = []
        roles: set[str] = set()
        for path in files:
            role = package.role_of(path)
            if path == layout.repository_root / SOURCE_IDENTITY_TEMPLATE:
                role = f"{SHARED_ROLE_PREFIX}{HARDWARE_LIMITS_COMPONENT_ID}"
            if role is None:
                findings.append(
                    unclassified_file(layout.repository_root, path, "outside recorded C++ facade")
                )
                continue
            roles.add(role)
            edges.extend(_file_edges(family, package, path, role))
        if package.name == "runner":
            findings.extend(_runner_external_findings(edges))
        unit_id = package.engine_id or f"cpp_shared:{package.name}"
        context = UnitContext(
            unit_id,
            "cpp",
            package.engine_id,
            migration_families(layout.decision, package.engine_id),
            unit_shared,
        )
        yield UnitAudit(
            context,
            f"record {layout.layout_path}",
            layout.layout_path,
            len(files),
            frozenset(roles),
            tuple(edges),
            tuple(findings),
        )


__all__ = ["audit_cpp_layout"]
