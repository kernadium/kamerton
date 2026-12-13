"""Shared C++ lexical patterns and scope-header classification for source and copy audits."""

from __future__ import annotations

import re

CPP_INTEGER_LITERAL = r"(?:0[xX][0-9a-fA-F']+|0[bB][01']+|[0-9][0-9']*)(?:[uUlLzZ]{0,3})"
CPP_INTEGER_LITERAL_RE = re.compile(rf"^{CPP_INTEGER_LITERAL}$")
CPP_RECORD_SCOPES = frozenset({"class", "struct", "union"})

_SCOPE_NAME = r"[A-Za-z_]\w*"
_QUALIFIED_SCOPE = rf"(?:::)?{_SCOPE_NAME}(?:\s*::\s*(?:inline\s+)?{_SCOPE_NAME})*"
_ATTRIBUTE_CLAUSE = re.compile(r"\[\[[^\[\]]*\]\]")
_ALIGNAS_START = re.compile(r"\balignas\s*\(")
_NAMESPACE_HEAD = re.compile(rf"(?:inline\s+)?namespace(?:\s+(?P<name>{_QUALIFIED_SCOPE}))?")
_TYPE_HEAD = re.compile(
    r"(struct|class|union|enum(?:\s+(?:class|struct))?)"
    rf"(?:\s+(?P<name>{_QUALIFIED_SCOPE})(?:\s*<[^;{{}}()]*>)?)?"
    r"(?:\s+final)?"
    r"(?:\s*:(?!:)\s*[\w\s:<>,.*&]+)?"
)


def skip_cpp_balanced(text: str, index: int, opening: str, closing: str) -> int | None:
    """Return index after the closing delimiter matching text[index], or None if unclosed."""
    depth = 1
    cursor = index + 1
    while cursor < len(text):
        character = text[cursor]
        depth += (character == opening) - (character == closing)
        cursor += 1
        if depth == 0:
            return cursor
    return None


def skip_cpp_angle_group(text: str, index: int) -> int | None:
    """Return index after the '>' closing text[index], ignoring '>' inside parentheses."""
    depth = 1
    paren_depth = 0
    cursor = index + 1
    while cursor < len(text):
        character = text[cursor]
        if character == "(":
            paren_depth += 1
        elif character == ")" and paren_depth:
            paren_depth -= 1
        elif not paren_depth:
            depth += (character == "<") - (character == ">")
            if depth == 0:
                return cursor + 1
        cursor += 1
    return None


def strip_cpp_template_prefixes(text: str) -> str:
    """Remove complete leading template parameter lists; fail closed on an unclosed '<'."""
    while match := re.match(r"template\s*<", text):
        end = skip_cpp_angle_group(text, match.end() - 1)
        if end is None:
            return ""
        text = text[end:].strip()
    return text


def strip_cpp_declaration_prefixes(text: str) -> str:
    """Strip C++ attribute clauses and leading template parameter lists from a declaration head."""
    return strip_cpp_template_prefixes(_ATTRIBUTE_CLAUSE.sub(" ", text).strip())


def strip_cpp_alignas(text: str) -> str | None:
    """Remove complete alignas(...) specifiers; return None if one is unclosed."""
    while match := _ALIGNAS_START.search(text):
        end = skip_cpp_balanced(text, match.end() - 1, "(", ")")
        if end is None:
            return None
        text = text[: match.start()] + " " + text[end:]
    return text


def _normalize_scope_name(raw_name: str) -> str:
    if not raw_name:
        return ""
    leading = "::" if raw_name.lstrip().startswith("::") else ""
    parts = [
        part.strip().removeprefix("inline ").strip()
        for part in raw_name.lstrip(":").split("::")
        if part.strip()
    ]
    return leading + "::".join(parts)


def cpp_scope_header(head: str) -> tuple[str, str] | None:
    """Return (kind, qualified_name) for a C++ namespace, class, struct, union or enum head."""
    cleaned = _ATTRIBUTE_CLAUSE.sub(" ", head).strip().removeprefix("export ").strip()
    stripped = strip_cpp_template_prefixes(cleaned)
    without_alignas = strip_cpp_alignas(stripped)
    if without_alignas is None:
        return None
    header = without_alignas.removeprefix("export ").strip()
    if namespace_match := _NAMESPACE_HEAD.fullmatch(header):
        return "namespace", _normalize_scope_name(namespace_match.group("name") or "")
    match = _TYPE_HEAD.fullmatch(header)
    if match is None:
        return None
    kind = match.group(1).split()[0]
    return kind, _normalize_scope_name(match.group("name") or "")
