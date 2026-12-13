"""Scoped C# type indexing and direct-member extraction for theory-data auditing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..csharp.audit import CSharpSourceSpan, csharp_source_spans, mask_csharp_non_code
from ..source_audit.source_audit_spans import matching_delimiter
from .csharp_theory_rows import matching_generic_close, skip_spaces, trim_slice

_NAMESPACE_FILE_SCOPED = re.compile(
    r"^[ \t]*namespace[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_.]*)[ \t]*;",
    re.MULTILINE,
)
_NAMESPACE_BLOCK = re.compile(
    r"^[ \t]*namespace[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_.]*)[ \t]*\{",
    re.MULTILINE,
)
_CLASS_DECLARATION = re.compile(
    r"\b(?:class|struct|interface|record(?:\s+(?:class|struct))?)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_TYPE_HEADER_GUARD = re.compile(
    r"^(?:(?:public|private|protected|internal|static|sealed|abstract|partial|file|new)\s+)*"
    r"(?:class|struct|interface|record)\b"
)
_MEMBER_MODIFIERS = (
    r"(?:(?:public|private|protected|internal|static|readonly|new|sealed|override|"
    r"virtual|unsafe|extern|required|partial)\s+)*"
)


@dataclass(frozen=True, slots=True)
class MemberDefinition:
    """One parsed C# property, field, or zero-argument method body."""

    return_type: str
    body_source: str
    body_masked: str
    is_block: bool


@dataclass(frozen=True, slots=True)
class CSharpDocument:
    """One C# test source alongside its masked view and parsed structural spans."""

    path: Path
    source: str
    masked: str
    spans: tuple[CSharpSourceSpan, ...]


@dataclass(frozen=True, slots=True)
class CSharpTypeDeclaration:
    """One C# class, struct, or record declaration indexed for theory-data lookup."""

    document: CSharpDocument
    name: str
    namespace: str
    qualified_name: str
    enclosing_name: str | None
    header_source: str
    header_masked: str
    body_start: int
    body_end: int
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class MemberDeclaration:
    """One direct top-level member declaration inside a C# type body."""

    source: str
    masked: str


class CSharpTypeIndex:
    """Scoped C# type resolver across all audited test source files."""

    def __init__(self, types: tuple[CSharpTypeDeclaration, ...]) -> None:
        self._types = types
        by_path: dict[Path, list[CSharpTypeDeclaration]] = {}
        for item in types:
            by_path.setdefault(item.document.path, []).append(item)
        self._by_path = {path: tuple(items) for path, items in by_path.items()}

    def enclosing_type(self, path: Path, offset: int) -> CSharpTypeDeclaration | None:
        """Return the innermost type whose body encloses ``offset``."""
        candidates = [
            item for item in self._by_path.get(path, ()) if item.body_start < offset < item.body_end
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda item: item.body_end - item.body_start)

    def declarations_of(
        self, declaration: CSharpTypeDeclaration
    ) -> tuple[CSharpTypeDeclaration, ...]:
        """Return all partial declarations sharing ``declaration.qualified_name``."""
        return tuple(
            item for item in self._types if item.qualified_name == declaration.qualified_name
        )

    def resolve_type(
        self, raw_name: str, origin: CSharpTypeDeclaration | None
    ) -> tuple[CSharpTypeDeclaration, ...]:
        """Resolve a concrete type name strictly, returning empty when missing or ambiguous."""
        target = raw_name.strip().removeprefix("global::")
        if not target or "<" in target:
            return ()
        if origin is not None:
            scoped = self._resolve_in_scope(target, origin)
            if scoped:
                return scoped
        return self._resolve_globally(target, origin.namespace if origin is not None else "")

    def _resolve_in_scope(
        self, target: str, origin: CSharpTypeDeclaration
    ) -> tuple[CSharpTypeDeclaration, ...]:
        same_file = self._by_path.get(origin.document.path, ())
        nested = tuple(
            item
            for item in same_file
            if item.enclosing_name == origin.qualified_name and item.name == target
        )
        if nested:
            return nested
        qualified = tuple(
            item
            for item in same_file
            if item.qualified_name.endswith(f".{target}") or item.qualified_name == target
        )
        if _is_single_logical_type(qualified):
            return qualified
        top_level = tuple(
            item for item in same_file if item.enclosing_name is None and item.name == target
        )
        return top_level if _is_single_logical_type(top_level) else ()

    def _resolve_globally(
        self, target: str, origin_namespace: str
    ) -> tuple[CSharpTypeDeclaration, ...]:
        exact = tuple(item for item in self._types if item.qualified_name == target)
        if exact:
            return exact if _is_single_logical_type(exact) else ()
        if origin_namespace:
            qualified_target = f"{origin_namespace}.{target}"
            in_ns = tuple(item for item in self._types if item.qualified_name == qualified_target)
            if in_ns:
                return in_ns if _is_single_logical_type(in_ns) else ()
        if "." in target:
            suffix = tuple(
                item for item in self._types if item.qualified_name.endswith(f".{target}")
            )
            return suffix if _is_single_logical_type(suffix) else ()
        simple = tuple(item for item in self._types if item.name == target)
        return simple if _is_single_logical_type(simple) else ()


def _is_single_logical_type(matches: Sequence[CSharpTypeDeclaration]) -> bool:
    return bool(matches) and len({item.qualified_name for item in matches}) == 1


def _namespace_at(masked: str, offset: int) -> str:
    file_match = _NAMESPACE_FILE_SCOPED.search(masked)
    if file_match is not None and file_match.start() < offset:
        return file_match.group("name")
    names: list[str] = []
    for match in _NAMESPACE_BLOCK.finditer(masked):
        if match.start() >= offset:
            break
        closing = matching_delimiter(masked, match.end() - 1, "{", "}")
        if closing is not None and match.end() - 1 < offset < closing:
            names.append(match.group("name"))
    return ".".join(names)


def _find_type_body_bounds(masked: str, after_name: int) -> tuple[int, int] | None:
    cursor = after_name
    length = len(masked)
    while cursor < length:
        character = masked[cursor]
        if character == "(":
            closing = matching_delimiter(masked, cursor, "(", ")")
            if closing is None:
                return None
            cursor = closing + 1
            continue
        if character == "<":
            closing_angle = matching_generic_close(masked, cursor)
            if closing_angle is not None:
                cursor = closing_angle + 1
                continue
        if character == ";":
            return (cursor, cursor)
        if character == "{":
            closing_brace = matching_delimiter(masked, cursor, "{", "}")
            return None if closing_brace is None else (cursor, closing_brace)
        cursor += 1
    return None


def _index_document_types(document: CSharpDocument) -> tuple[CSharpTypeDeclaration, ...]:
    raw_spans = [
        (match.group("name"), match.start(), bounds[0], bounds[1])
        for match in _CLASS_DECLARATION.finditer(document.masked)
        if (bounds := _find_type_body_bounds(document.masked, match.end())) is not None
    ]
    declared: list[CSharpTypeDeclaration] = []
    for name, start_offset, body_start, body_end in raw_spans:
        namespace = _namespace_at(document.masked, start_offset)
        enclosing = [
            (other_start, other_name)
            for other_name, other_start, other_body, other_end in raw_spans
            if other_start != start_offset
            and document.masked[other_body] == "{"
            and other_body < start_offset < other_end
        ]
        chain = [other_name for _, other_name in sorted(enclosing)]
        enclosing_name = ".".join(part for part in (namespace, *chain) if part) if chain else None
        qualified = ".".join(part for part in (namespace, *chain, name) if part)
        declared.append(
            CSharpTypeDeclaration(
                document=document,
                name=name,
                namespace=namespace,
                qualified_name=qualified,
                enclosing_name=enclosing_name,
                header_source=document.source[start_offset:body_start],
                header_masked=document.masked[start_offset:body_start],
                body_start=body_start,
                body_end=body_end,
                start_offset=start_offset,
                end_offset=body_end,
            )
        )
    return tuple(declared)


def build_csharp_type_index(documents: Sequence[CSharpDocument]) -> CSharpTypeIndex:
    """Build a C# type declaration index across all audited test files."""
    all_types: list[CSharpTypeDeclaration] = []
    for document in documents:
        all_types.extend(_index_document_types(document))
    return CSharpTypeIndex(tuple(all_types))


def load_csharp_documents(test_paths: Sequence[Path]) -> tuple[CSharpDocument, ...]:
    """Read, mask, and span-index each C# test file once."""
    documents: list[CSharpDocument] = []
    for path in test_paths:
        source = path.read_text(encoding="utf-8")
        masked = mask_csharp_non_code(source)
        documents.append(CSharpDocument(path, source, masked, csharp_source_spans(masked)))
    return tuple(documents)


def _find_statement_semicolon(masked: str, start: int) -> int | None:
    depth = 0
    for offset in range(start, len(masked)):
        character = masked[offset]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif character == ";" and depth == 0:
            return offset
    return None


def _advance_member_end(body_msk: str, start: int) -> int | None:
    cursor = start
    length = len(body_msk)
    has_equals = False
    while cursor < length:
        character = body_msk[cursor]
        if character in "[(":
            closer = "]" if character == "[" else ")"
            closing = matching_delimiter(body_msk, cursor, character, closer)
            if closing is None:
                return None
            cursor = closing + 1
            continue
        if character == "=":
            has_equals = True
            cursor += 1
            continue
        if character == "{":
            close_brace = matching_delimiter(body_msk, cursor, "{", "}")
            if close_brace is None:
                return None
            if has_equals:
                cursor = close_brace + 1
                continue
            after = skip_spaces(body_msk, close_brace + 1)
            if after < length and body_msk[after] == "=":
                semi = _find_statement_semicolon(body_msk, after)
                return None if semi is None else semi + 1
            return close_brace + 1
        if character == ";":
            return cursor + 1
        cursor += 1
    return cursor


def direct_type_members(declaration: CSharpTypeDeclaration) -> tuple[MemberDeclaration, ...]:
    """Extract direct top-level member declarations inside a C# type body."""
    if declaration.document.masked[declaration.body_start] != "{":
        return ()
    body_src = declaration.document.source[declaration.body_start + 1 : declaration.body_end]
    body_msk = declaration.document.masked[declaration.body_start + 1 : declaration.body_end]
    members: list[MemberDeclaration] = []
    offset = 0
    length = len(body_msk)
    while offset < length:
        offset = skip_spaces(body_msk, offset)
        if offset >= length:
            break
        end = _advance_member_end(body_msk, offset)
        if end is None:
            return ()
        member_src, member_msk = trim_slice(body_src[offset:end], body_msk[offset:end])
        if member_msk:
            members.append(MemberDeclaration(member_src, member_msk))
        offset = end
    return tuple(members)


def strip_leading_attributes(source: str, masked: str) -> tuple[str, str]:
    """Strip leading C# ``[...]`` attribute blocks from a member declaration."""
    src, msk = trim_slice(source, masked)
    while msk.startswith("["):
        closing = matching_delimiter(msk, 0, "[", "]")
        if closing is None:
            return (src, msk)
        src, msk = trim_slice(src[closing + 1 :], msk[closing + 1 :])
    return (src, msk)


def _parse_property_accessor(
    return_type: str, inner_src: str, inner_msk: str
) -> MemberDefinition | None:
    if not inner_msk.startswith("get"):
        return None
    rest = inner_msk[3:].lstrip()
    if rest.startswith("=>") and inner_msk.endswith(";"):
        arrow = inner_msk.index("=>")
        expr_src, expr_msk = trim_slice(inner_src[arrow + 2 : -1], inner_msk[arrow + 2 : -1])
        return MemberDefinition(return_type, expr_src, expr_msk, is_block=False)
    if rest.startswith("{"):
        brace = inner_msk.index("{")
        end_brace = matching_delimiter(inner_msk, brace, "{", "}")
        if end_brace is None or inner_msk[end_brace + 1 :].strip():
            return None
        return MemberDefinition(
            return_type,
            inner_src[brace + 1 : end_brace],
            inner_msk[brace + 1 : end_brace],
            is_block=True,
        )
    return None


def _parse_property_or_field_body(
    return_type: str, tail_src: str, tail_msk: str
) -> MemberDefinition | None:
    t_src, t_msk = trim_slice(tail_src, tail_msk)
    if t_msk.startswith("=>") and t_msk.endswith(";"):
        expr_src, expr_msk = trim_slice(t_src[2:-1], t_msk[2:-1])
        return MemberDefinition(return_type, expr_src, expr_msk, is_block=False)
    if t_msk.startswith("=") and not t_msk.startswith("==") and t_msk.endswith(";"):
        expr_src, expr_msk = trim_slice(t_src[1:-1], t_msk[1:-1])
        return MemberDefinition(return_type, expr_src, expr_msk, is_block=False)
    if not t_msk.startswith("{"):
        return None
    closing = matching_delimiter(t_msk, 0, "{", "}")
    if closing is None:
        return None
    inner_src, inner_msk = trim_slice(t_src[1:closing], t_msk[1:closing])
    after_src, after_msk = trim_slice(t_src[closing + 1 :], t_msk[closing + 1 :])
    if inner_msk == "get;" and after_msk.startswith("=") and after_msk.endswith(";"):
        expr_src, expr_msk = trim_slice(after_src[1:-1], after_msk[1:-1])
        return MemberDefinition(return_type, expr_src, expr_msk, is_block=False)
    return None if after_msk else _parse_property_accessor(return_type, inner_src, inner_msk)


def parse_method_body(return_type: str, tail_src: str, tail_msk: str) -> MemberDefinition | None:
    """Parse a zero-argument C# method's expression or block body."""
    t_src, t_msk = trim_slice(tail_src, tail_msk)
    if not t_msk.startswith("("):
        return None
    closing = matching_delimiter(t_msk, 0, "(", ")")
    if closing is None or t_msk[1:closing].strip():
        return None
    rest_src, rest_msk = trim_slice(t_src[closing + 1 :], t_msk[closing + 1 :])
    if rest_msk.startswith("=>") and rest_msk.endswith(";"):
        expr_src, expr_msk = trim_slice(rest_src[2:-1], rest_msk[2:-1])
        return MemberDefinition(return_type, expr_src, expr_msk, is_block=False)
    if rest_msk.startswith("{") and matching_delimiter(rest_msk, 0, "{", "}") == len(rest_msk) - 1:
        return MemberDefinition(return_type, rest_src[1:-1], rest_msk[1:-1], is_block=True)
    return None


def match_member_declaration(
    member: MemberDeclaration, member_name: str
) -> tuple[bool, MemberDefinition | None]:
    """Match a direct member named ``member_name`` and parse it if static and parameterless."""
    src, msk = strip_leading_attributes(member.source, member.masked)
    if _TYPE_HEADER_GUARD.match(msk) is not None:
        return (False, None)
    pattern = re.compile(
        rf"^(?P<mods>{_MEMBER_MODIFIERS})"
        r"(?P<return_type>[A-Za-z_][A-Za-z0-9_.:<>,? \t\[\]]+?)\s+"
        rf"{re.escape(member_name)}(?=\s*(?:=>|=|\{{|\(|<))"
    )
    match = pattern.match(msk)
    if match is None:
        return (False, None)
    mods = match.group("mods").split()
    return_type = match.group("return_type").strip()
    tail_src, tail_msk = src[match.end() :], msk[match.end() :]
    if "static" not in mods or tail_msk.lstrip().startswith("<"):
        return (True, None)
    if tail_msk.lstrip().startswith("("):
        return (True, parse_method_body(return_type, tail_src, tail_msk))
    return (True, _parse_property_or_field_body(return_type, tail_src, tail_msk))


__all__ = [
    "CSharpDocument",
    "CSharpTypeDeclaration",
    "CSharpTypeIndex",
    "MemberDeclaration",
    "MemberDefinition",
    "build_csharp_type_index",
    "direct_type_members",
    "load_csharp_documents",
    "match_member_declaration",
    "parse_method_body",
    "strip_leading_attributes",
]
