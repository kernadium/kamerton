"""C++ numeric-literal data tables carry no executable logic, so pure tables are not reported.

Rule: a C++ clone occurrence is skipped as a numeric-literal table only when every non-whitespace
character of its comment-stripped span lies inside one or more numeric-literal tables that together
hold at least 16 numeric literals. A numeric-literal table is a brace-enclosed initializer whose
elements are exclusively numeric literals (decimal, binary, hexadecimal or hexadecimal floating,
with digit separators and suffixes, an optional unary `+` or `-`, and nested braces), followed by
`;`, and introduced either by a `const` or `constexpr` declaration of one named variable at
namespace or block scope, written `name = {` or `name{`, of any declared type, or by
`return Type{`. A table runs from the first token of its declaration, or from `return`, through
the `;` after its closing brace, so its declaration line and its closing `};` belong to it, and a
span that runs from one table into the next is skipped. A clone group is dropped only when fewer
than two non-table occurrences remain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..source_audit.source_audit_cpp_scopes import (
    CPP_INTEGER_LITERAL_RE,
    CPP_RECORD_SCOPES,
    cpp_scope_header,
)
from .duplication_reports import CloneSite
from .import_blocks import cpp_code, line_starts, line_text, site_bounds_offsets

MIN_NUMERIC_TABLE_LITERALS = 16
_MIN_QUALIFIED_DECLARATION_TOKENS = 3  # qualifier, type and variable name
_CPP_NUMERIC = (
    r"(?:0[xX][0-9a-fA-F']+(?:\.[0-9a-fA-F']*)?(?:[pP][+-]?[0-9']+)?"
    r"|0[bB][01']+"
    r"|[0-9][0-9']*(?:\.[0-9']*)?(?:[eE][+-]?[0-9']+)?"
    r"|\.[0-9']+(?:[eE][+-]?[0-9']+)?)"
    r"(?:[uUlLfFzZ]{0,3})"
)
_LEXER = re.compile(
    r"(?P<PREPROC>^[ \t]*#[^\n]*)"
    rf"|(?P<NUMERIC>(?<![A-Za-z0-9_]){_CPP_NUMERIC}(?![A-Za-z0-9_]))"
    r"|(?P<SCOPE>::)"
    r"|(?P<IDENT>[A-Za-z_]\w*)"
    r"|(?P<PUNCT>[{}\[\]<>,;=+-])"
    r"|(?P<OTHER>\S)",
    re.MULTILINE,
)
_CONST_QUALIFIERS = frozenset({"const", "constexpr"})
_STORAGE_QUALIFIERS = frozenset({"static", "inline", "constexpr", "const"})
_ACCESS_SPECIFIERS = frozenset({"public", "private", "protected"})
_DISALLOWED_HEADER_WORDS = frozenset(
    {
        "alignof",
        "break",
        "case",
        "catch",
        "class",
        "co_await",
        "co_return",
        "co_yield",
        "continue",
        "decltype",
        "default",
        "delete",
        "do",
        "else",
        "enum",
        "for",
        "goto",
        "if",
        "namespace",
        "new",
        "operator",
        "return",
        "sizeof",
        "struct",
        "switch",
        "template",
        "throw",
        "try",
        "typedef",
        "union",
        "using",
        "while",
    }
)
_RESERVED_NAME_WORDS = _DISALLOWED_HEADER_WORDS | _STORAGE_QUALIFIERS
_BOUNDARY_KINDS = frozenset({"PREPROC"})
_BOUNDARY_TEXT = frozenset({";", "{", "}"})


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _TableSpan:
    start: int
    end: int
    literal_offsets: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CppCodeLayout:
    """Comment-stripped C++ source and its verified file-level numeric-literal table spans."""

    source: str
    code: str
    line_starts: tuple[int, ...]
    tables: tuple[_TableSpan, ...]


def _tokenize_cpp(code: str, masked: str) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    for match in _LEXER.finditer(code):
        kind = match.lastgroup or "OTHER"
        start, end = match.span()
        # Any non-whitespace token hidden in masked is a string/char literal, never numeric syntax.
        if kind != "PREPROC" and masked[start:end].strip() != code[start:end].strip():
            kind = "OTHER"
        tokens.append(_Token(kind, match.group(0), start, end))
    return tuple(tokens)


def _is_pure_int_token(token: _Token) -> bool:
    return token.kind == "NUMERIC" and CPP_INTEGER_LITERAL_RE.fullmatch(token.text) is not None


def _parse_c_array_bounds(tokens: tuple[_Token, ...], index: int) -> int | None:
    dimensions = 0
    while index < len(tokens) and tokens[index].text == "[":
        if index + 1 < len(tokens) and tokens[index + 1].text == "]":
            index += 2
        elif (
            index + 2 < len(tokens)
            and _is_pure_int_token(tokens[index + 1])
            and tokens[index + 2].text == "]"
        ):
            index += 3
        else:
            return None
        dimensions += 1
    return index if dimensions > 0 else None


def _is_table_type(tokens: tuple[_Token, ...]) -> bool:
    """Recognize type names, qualification and balanced literal template arguments."""
    if not tokens or tokens[0].kind != "IDENT":
        return False
    depth = 0
    for token in tokens:
        if token.text == "<":
            depth += 1
        elif token.text == ">" and depth:
            depth -= 1
        elif (
            (token.kind == "IDENT" and token.text not in _DISALLOWED_HEADER_WORDS)
            or token.kind == "SCOPE"
            or token.text in {"*", "&"}
            or (depth and (token.text == "," or _is_pure_int_token(token)))
        ):
            continue
        else:
            return False
    return depth == 0


def _matches_header(header: tuple[_Token, ...], *, class_scope: bool) -> bool:
    if not header or class_scope:
        return False
    if header[0].text == "return":
        return _is_table_type(header[1:])
    if header[-1].text == "=":
        header = header[:-1]
    bound = next((index for index, token in enumerate(header) if token.text == "["), len(header))
    if bound < len(header) and _parse_c_array_bounds(header, bound) != len(header):
        return False
    declaration = header[:bound]
    return (
        len(declaration) >= _MIN_QUALIFIED_DECLARATION_TOKENS
        and declaration[-1].kind == "IDENT"
        and declaration[-1].text not in _RESERVED_NAME_WORDS
        and any(token.text in _CONST_QUALIFIERS for token in declaration[:-1])
        and _is_table_type(declaration[:-1])
    )


def _parse_numeric_item(
    tokens: tuple[_Token, ...], index: int
) -> tuple[int, list[tuple[int, int]]] | None:
    token = tokens[index]
    if token.kind == "PUNCT" and token.text == "{":
        return _parse_numeric_brace_list(tokens, index)
    if token.kind == "PUNCT" and token.text in {"+", "-"}:
        next_index = index + 1
        if next_index >= len(tokens) or tokens[next_index].kind != "NUMERIC":
            return None
        numeric = tokens[next_index]
        return next_index + 1, [(numeric.start, numeric.end)]
    if token.kind == "NUMERIC":
        return index + 1, [(token.start, token.end)]
    return None


def _parse_numeric_brace_list(
    tokens: tuple[_Token, ...], open_index: int
) -> tuple[int, list[tuple[int, int]]] | None:
    """Parse ``{ ... }`` containing strictly nested braces and signed/unsigned numeric literals."""
    if open_index >= len(tokens) or tokens[open_index].text != "{":
        return None
    literals: list[tuple[int, int]] = []
    index = open_index + 1
    expect_item = True
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "PUNCT" and token.text == "}":
            return index + 1, literals
        if not expect_item:
            if token.kind != "PUNCT" or token.text != ",":
                return None
            expect_item = True
            index += 1
            continue
        parsed = _parse_numeric_item(tokens, index)
        if parsed is None:
            return None
        index, item_literals = parsed
        literals.extend(item_literals)
        expect_item = False
    return None


def _is_access_specifier(tokens: tuple[_Token, ...], header_start: int, index: int) -> bool:
    return (
        tokens[index].text == ":"
        and index == header_start + 1
        and tokens[header_start].text in _ACCESS_SPECIFIERS
    )


def _is_class_scope(head_text: str, header: tuple[_Token, ...]) -> bool:
    """Return True for any record scope; unparsed record heads fail closed as class scope."""
    scope = cpp_scope_header(head_text)
    if scope is not None:
        return scope[0] in CPP_RECORD_SCOPES
    return any(token.kind == "IDENT" and token.text in CPP_RECORD_SCOPES for token in header)


def _find_numeric_tables(masked: str, tokens: tuple[_Token, ...]) -> tuple[_TableSpan, ...]:
    tables: list[_TableSpan] = []
    index = 0
    header_start = 0
    class_scopes: list[bool] = []
    while index < len(tokens):
        token = tokens[index]
        if token.text == "{":
            header = tokens[header_start:index]
            if _matches_header(header, class_scope=bool(class_scopes and class_scopes[-1])):
                parsed = _parse_numeric_brace_list(tokens, index)
                if parsed and parsed[0] < len(tokens) and tokens[parsed[0]].text == ";":
                    semicolon = tokens[parsed[0]]
                    tables.append(_TableSpan(header[0].start, semicolon.end, tuple(parsed[1])))
                    index = header_start = parsed[0] + 1
                    continue
            head_text = masked[header[0].start : token.start] if header else ""
            class_scopes.append(_is_class_scope(head_text, header))
        elif token.text == "}" and class_scopes:
            class_scopes.pop()
        elif _is_access_specifier(tokens, header_start, index):
            header_start = index + 1
        if token.kind in _BOUNDARY_KINDS or token.text in _BOUNDARY_TEXT:
            header_start = index + 1
        index += 1
    return tuple(tables)


def cpp_code_layout(source: str) -> CppCodeLayout:
    """Prepare one comment-stripped C++ layout with all verified numeric-literal table spans."""
    code, masked = cpp_code(source)
    tokens = _tokenize_cpp(code, masked)
    return CppCodeLayout(
        source=source,
        code=code,
        line_starts=line_starts(source),
        tables=_find_numeric_tables(masked, tokens),
    )


def is_cpp_numeric_table(layout: CppCodeLayout, site: CloneSite) -> bool:
    """Whether a C++ clone site lies wholly inside verified numeric tables (>=16 literals)."""
    start, end = site_bounds_offsets(layout.source, layout.line_starts, site)
    if site.start_column == 0 and site.end_column == 0:
        line_text_value = line_text(layout.source, layout.line_starts, site.end)
        end = layout.line_starts[site.end - 1] + len(line_text_value)
    overlapping = [table for table in layout.tables if table.start < end and start < table.end]
    if not overlapping:
        return False
    position = start
    for table in overlapping:
        gap_end = min(table.start, end)
        if position < gap_end and layout.code[position:gap_end].strip():
            return False
        position = max(position, min(table.end, end))
    if position < end and layout.code[position:end].strip():
        return False
    return sum(len(table.literal_offsets) for table in overlapping) >= MIN_NUMERIC_TABLE_LITERALS
