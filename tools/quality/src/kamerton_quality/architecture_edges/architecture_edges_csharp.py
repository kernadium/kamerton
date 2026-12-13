"""C# namespace and project graph of the recorded .NET family, classified for the ARCH-001 matrix.

Direct C# dependencies are lexical: ``using`` directives (file-level, ``static`` and aliases),
fully or partially qualified project namespace references, simple names of top-level types declared
in a namespace imported by a file or project-global ``using`` (csproj ``<Using>`` or ``global
using``), and project-global aliases. Top-level type names of the file's own namespace and its
ancestors shadow imported names, as they do for the compiler. Extension-method calls through a
project-global using name no type and are outside this lexical model.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from ..csharp.audit import mask_csharp_non_code

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_NAMESPACE = re.compile(
    rf"^[ \t]*namespace\s+(?P<name>{_IDENTIFIER}(?:\.{_IDENTIFIER})*)\s*[;{{]",
    re.MULTILINE,
)
_TYPE = re.compile(
    rf"(?<![A-Za-z0-9_.])(?:class|struct|interface|enum|record(?:\s+(?:class|struct))?)\s+"
    rf"(?P<name>{_IDENTIFIER})"
)
_DELEGATE = re.compile(rf"(?<![A-Za-z0-9_.])delegate\s+[^;(]*?\s(?P<name>{_IDENTIFIER})\s*[<(]")
_USING = re.compile(
    rf"^[ \t]*(?P<global>global\s+)?using\s+(?P<static>static\s+)?"
    rf"(?:(?P<alias>{_IDENTIFIER})\s*=\s*)?(?P<target>[A-Za-z_][^;=]*?)\s*;",
    re.MULTILINE,
)
_QUALIFIED = re.compile(rf"(?<![A-Za-z0-9_.])(?:global::)?(?P<name>Kamerton(?:\.{_IDENTIFIER})+)")
_SIMPLE = re.compile(r"(?<![A-Za-z0-9_.@])(?P<name>[A-Z][A-Za-z0-9_]*)\b(?P<after>\s*\(?)")
_NEW = re.compile(r"\bnew\s+$")
_STANDARD_ROOTS = ("System", "Microsoft.CSharp", "Microsoft.VisualBasic", "Microsoft.Win32")


@dataclass(frozen=True, slots=True)
class UsingDirective:
    line: int
    target: str
    alias: str | None
    is_static: bool
    is_global: bool


@dataclass(frozen=True, slots=True)
class CSharpFile:
    path: Path
    project_id: str
    namespace: str
    usings: tuple[UsingDirective, ...]


@dataclass(frozen=True, slots=True)
class CSharpFamily:
    """Every production file, namespace and top-level type of the recorded projects."""

    files: tuple[CSharpFile, ...]
    namespace_projects: Mapping[str, frozenset[str]]
    types_by_namespace: Mapping[str, frozenset[str]]
    global_usings: Mapping[str, tuple[UsingDirective, ...]]


@dataclass(frozen=True, slots=True)
class CSharpReference:
    line: int
    namespace: str


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def is_standard_namespace(name: str) -> bool:
    return any(name == root or name.startswith(f"{root}.") for root in _STANDARD_ROOTS)


def _usings(masked: str) -> tuple[UsingDirective, ...]:
    return tuple(
        UsingDirective(
            line=_line(masked, match.start()),
            target=re.sub(r"\s+", "", re.sub(r"<.*$", "", match.group("target"))),
            alias=match.group("alias"),
            is_static=match.group("static") is not None,
            is_global=match.group("global") is not None,
        )
        for match in _USING.finditer(masked)
    )


def _top_level_types(masked: str) -> tuple[str, ...]:
    names: list[str] = []
    for pattern in (_TYPE, _DELEGATE):
        for match in pattern.finditer(masked):
            depth = masked.count("{", 0, match.start()) - masked.count("}", 0, match.start())
            if depth == 0:
                names.append(match.group("name"))
    return tuple(names)


def _project_usings(project_file: Path) -> tuple[UsingDirective, ...]:
    root = ElementTree.parse(project_file).getroot()
    rows: list[UsingDirective] = []
    for element in root.iter("Using"):
        include = element.get("Include")
        if include:
            rows.append(
                UsingDirective(
                    line=0,
                    target=re.sub(r"<.*$", "", include).strip(),
                    alias=element.get("Alias"),
                    is_static=element.get("Static", "").lower() == "true",
                    is_global=True,
                )
            )
    return tuple(rows)


def project_references(project_file: Path) -> tuple[tuple[int, Path], ...]:
    """Return every ``ProjectReference`` of one project with its line and resolved path."""

    text = project_file.read_text(encoding="utf-8")
    rows: list[tuple[int, Path]] = []
    for match in re.finditer(r'<ProjectReference\s+Include="(?P<path>[^"]+)"', text):
        target = (project_file.parent / match.group("path").replace("\\", "/")).resolve()
        rows.append((_line(text, match.start()), target))
    return tuple(rows)


def package_references(project_file: Path) -> tuple[tuple[int, str], ...]:
    text = project_file.read_text(encoding="utf-8")
    return tuple(
        (_line(text, match.start()), match.group("name"))
        for match in re.finditer(r'<PackageReference\s+Include="(?P<name>[^"]+)"', text)
    )


def load_csharp_family(projects: Mapping[str, Path]) -> CSharpFamily:
    """Parse every production project (id -> csproj path) of the recorded .NET layout."""

    files: list[CSharpFile] = []
    namespace_projects: dict[str, set[str]] = defaultdict(set)
    types: dict[str, set[str]] = defaultdict(set)
    global_usings: dict[str, list[UsingDirective]] = defaultdict(list)
    for project_id, project_file in sorted(projects.items()):
        global_usings[project_id].extend(_project_usings(project_file))
        for path in sorted(project_file.parent.rglob("*.cs")):
            relative_parts = path.relative_to(project_file.parent).parts
            if relative_parts[0] in {"bin", "obj"} or path.is_symlink():
                continue
            masked = mask_csharp_non_code(path.read_text(encoding="utf-8"))
            namespace_match = _NAMESPACE.search(masked)
            namespace = namespace_match.group("name") if namespace_match else ""
            usings = _usings(masked)
            global_usings[project_id].extend(using for using in usings if using.is_global)
            files.append(CSharpFile(path, project_id, namespace, usings))
            namespace_projects[namespace].add(project_id)
            types[namespace].update(_top_level_types(masked))
    return CSharpFamily(
        files=tuple(files),
        namespace_projects={key: frozenset(value) for key, value in namespace_projects.items()},
        types_by_namespace={key: frozenset(value) for key, value in types.items()},
        global_usings={key: tuple(value) for key, value in global_usings.items()},
    )


def known_namespace(family: CSharpFamily, dotted: str) -> str | None:
    """Return the longest declared namespace that prefixes a dotted reference."""

    parts = dotted.split(".")
    for length in range(len(parts), 0, -1):
        candidate = ".".join(parts[:length])
        if candidate in family.namespace_projects:
            return candidate
    return None


def _ancestors(namespace: str) -> tuple[str, ...]:
    parts = namespace.split(".")
    return tuple(".".join(parts[:length]) for length in range(1, len(parts)))


def _shadowing_types(family: CSharpFamily, namespace: str) -> frozenset[str]:
    names: set[str] = set()
    for owner in (namespace, *_ancestors(namespace)):
        names.update(family.types_by_namespace.get(owner, ()))
    return frozenset(names)


def _imported(family: CSharpFamily, usings: tuple[UsingDirective, ...]) -> dict[str, str]:
    """Map each simple name visible through namespace/alias usings to its owning namespace."""

    visible: dict[str, str] = {}
    for using in usings:
        owner = known_namespace(family, using.target)
        if owner is None:
            continue
        if using.alias is not None:
            visible[using.alias] = owner
        elif using.is_static or using.target != owner:
            continue
        else:
            visible.update(dict.fromkeys(family.types_by_namespace.get(owner, ()), owner))
    return visible


def _partial_references(
    family: CSharpFamily, source: CSharpFile, code: str, shadowing: frozenset[str]
) -> Iterator[CSharpReference]:
    """References qualified relative to an enclosing namespace, such as ``Engine.Registry``.

    Only a continuation naming a declared top-level type or sub-namespace counts, so a member or
    local that happens to share a namespace segment's spelling is not mistaken for a reference.
    """

    for ancestor in _ancestors(source.namespace):
        for namespace in family.namespace_projects:
            if not namespace.startswith(f"{ancestor}.") or namespace == source.namespace:
                continue
            relative = namespace.removeprefix(f"{ancestor}.")
            if relative.partition(".")[0] in shadowing:
                continue
            pattern = rf"(?<![A-Za-z0-9_.]){re.escape(relative)}\.(?P<next>{_IDENTIFIER})"
            for match in re.finditer(pattern, code):
                continuation = match.group("next")
                if continuation in family.types_by_namespace.get(namespace, ()) or (
                    f"{namespace}.{continuation}" in family.namespace_projects
                ):
                    yield CSharpReference(_line(code, match.start()), namespace)


def _simple_references(
    code: str, visible: Mapping[str, str], shadowing: frozenset[str]
) -> Iterator[CSharpReference]:
    for match in _SIMPLE.finditer(code):
        name = match.group("name")
        owner = visible.get(name)
        if owner is None or name in shadowing:
            continue
        is_call = match.group("after").endswith("(")
        if is_call and _NEW.search(code[max(0, match.start() - 8) : match.start()]) is None:
            continue
        yield CSharpReference(_line(code, match.start()), owner)


def file_references(family: CSharpFamily, source: CSharpFile) -> tuple[CSharpReference, ...]:
    """Return every direct namespace reference of one production file, de-duplicated per line."""

    masked = mask_csharp_non_code(source.path.read_text(encoding="utf-8"))
    references = [
        CSharpReference(using.line, known_namespace(family, using.target) or using.target)
        for using in source.usings
        if not using.is_global
    ]
    code = _USING.sub(lambda match: " " * len(match.group(0)), masked)
    code = _NAMESPACE.sub(lambda match: " " * len(match.group(0)), code)
    for match in _QUALIFIED.finditer(code):
        owner = known_namespace(family, match.group("name"))
        if owner is not None:
            references.append(CSharpReference(_line(code, match.start()), owner))
    shadowing = _shadowing_types(family, source.namespace)
    references.extend(_partial_references(family, source, code, shadowing))
    local_usings = tuple(using for using in source.usings if not using.is_global)
    visible = _imported(family, (*family.global_usings.get(source.project_id, ()), *local_usings))
    references.extend(_simple_references(code, visible, shadowing))
    return tuple(sorted(set(references), key=lambda row: (row.line, row.namespace)))


__all__ = [
    "CSharpFamily",
    "CSharpFile",
    "CSharpReference",
    "UsingDirective",
    "file_references",
    "is_standard_namespace",
    "known_namespace",
    "load_csharp_family",
    "package_references",
    "project_references",
]
