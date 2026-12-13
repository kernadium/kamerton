"""Length-preserving Rust masking, attribute, and item-span helpers.

The deterministic model masks nested comments plus cooked, raw, byte, character, and C-string
literals while preserving every offset and newline. An item span begins at its declaration and ends
at its balanced closing brace or top-level semicolon. Function complexity is one plus lexical
``if``, ``for``, ``while``, ``loop``, match-arm ``=>``, ``&&``, and ``||`` tokens in its own body.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from .source_audit_spans import lexical_code_line_numbers, matching_delimiter

_FUNCTION = re.compile(
    r"^[ \t]*(?:(?:pub(?:\([^\r\n)]*\))?|const|async|unsafe|extern)\s+)*"
    r"fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_TYPE = re.compile(
    r"^[ \t]*(?:(?:pub(?:\([^\r\n)]*\))?|unsafe|auto)\s+)*"
    r"(?P<kind>struct|enum|union|trait|impl)\b(?:\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*))?",
    re.MULTILINE,
)
_MODULE = re.compile(
    r"^[ \t]*(?:pub(?:\([^\r\n)]*\))?\s+)?mod\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_RAW_LITERAL = re.compile(r"(?:br|cr|r)(?P<hashes>#{0,255})\"")
_NON_CODE_START = re.compile(r"""//|/\*|r(?=[#"])|b(?=[r"'])|c(?=[r"])|["']""")
_ATTRIBUTE_START = re.compile(r"#\s*!?\s*\[")
_ATTRIBUTE_NAME = re.compile(r"#\s*!?\s*\[\s*(?P<name>[A-Za-z_][A-Za-z0-9_:]*)")
_BRANCH = re.compile(r"\b(?:if|for|while|loop)\b|&&|\|\||=>")
_IMPORT = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:use|extern\s+crate)\b[\w\s:{},*$]*;")


@dataclass(frozen=True, slots=True)
class RustSourceSpan:
    kind: str
    name: str
    start_offset: int
    body_offset: int
    end_offset: int
    line_number: int
    line_count: int
    complexity: int


@dataclass(frozen=True, slots=True)
class RustAttribute:
    name: str
    text: str
    code: str
    start_offset: int
    end_offset: int
    line_number: int


def _line(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def _mask_range(characters: list[str], start: int, end: int) -> None:
    for offset in range(start, min(end, len(characters))):
        if characters[offset] not in {"\r", "\n"}:
            characters[offset] = " "


def _block_comment_end(source: str, start: int) -> int:
    depth = 1
    offset = start + 2
    while offset < len(source) and depth:
        if source.startswith("/*", offset):
            depth += 1
            offset += 2
        elif source.startswith("*/", offset):
            depth -= 1
            offset += 2
        else:
            offset += 1
    return offset


def _raw_literal_end(source: str, start: int) -> int | None:
    match = _RAW_LITERAL.match(source, start)
    if match is None:
        return None
    terminator = '"' + match.group("hashes")
    closing = source.find(terminator, match.end())
    return len(source) if closing < 0 else closing + len(terminator)


def _character_literal_end(source: str, quote_offset: int) -> int | None:
    value_offset = quote_offset + 1
    if value_offset >= len(source) or source[value_offset] in {"\r", "\n", "'"}:
        return None
    if source[value_offset] != "\\":
        ending_quote = value_offset + 1
    elif source.startswith("\\u{", value_offset):
        brace = source.find("}", value_offset + 3)
        ending_quote = brace + 1 if brace >= 0 else -1
    elif source.startswith("\\x", value_offset):
        ending_quote = value_offset + 4
    else:
        ending_quote = value_offset + 2
    if ending_quote < len(source) and source[ending_quote] == "'":
        return ending_quote + 1
    return None


def _quoted_literal_end(source: str, start: int) -> int | None:
    prefix_length = 1 if source.startswith(('b"', 'c"', "b'"), start) else 0
    quote_offset = start + prefix_length
    if quote_offset >= len(source) or source[quote_offset] not in {'"', "'"}:
        return None
    if source[quote_offset] == "'":
        return _character_literal_end(source, quote_offset)
    offset = quote_offset + 1
    while offset < len(source):
        if source[offset] == "\\":
            offset += 2
        elif source[offset] == '"':
            return offset + 1
        else:
            offset += 1
    return len(source)


def _non_code_span(source: str, start: int) -> tuple[int, str] | None:
    if source.startswith("//", start):
        ending = source.find("\n", start + 2)
        return (len(source) if ending < 0 else ending, "comment")
    if source.startswith("/*", start):
        return _block_comment_end(source, start), "comment"
    raw_end = _raw_literal_end(source, start)
    if raw_end is not None:
        return raw_end, "literal"
    quoted_end = _quoted_literal_end(source, start)
    return (quoted_end, "literal") if quoted_end is not None else None


def _non_code_spans(source: str) -> Iterator[tuple[int, int, str]]:
    """Walk comments and literals once, skipping token-like text inside each span."""
    offset = 0
    while candidate := _NON_CODE_START.search(source, offset):
        offset = candidate.start()
        span = _non_code_span(source, offset)
        if span is None:
            offset += 1
            continue
        ending, kind = span
        yield offset, ending, kind
        offset = max(ending, offset + 1)


def mask_rust_non_code(
    source: str, *, preserve_comments: bool = False, preserve_literals: bool = False
) -> str:
    """Mask Rust comments and literals without changing offsets or newline positions."""

    characters = list(source)
    for offset, ending, kind in _non_code_spans(source):
        preserve = (kind == "comment" and preserve_comments) or (
            kind == "literal" and preserve_literals
        )
        if not preserve:
            _mask_range(characters, offset, ending)
    return "".join(characters)


def rust_import_ranges(source: str, *, masked: str | None = None) -> tuple[tuple[int, int], ...]:
    """Select complete use/extern-crate items; attributes and later code remain code."""
    code = mask_rust_non_code(source) if masked is None else masked
    return tuple(match.span() for match in _IMPORT.finditer(code))


def rust_code_line_numbers(
    source: str,
    *,
    masked: str | None = None,
    attributes: Sequence[RustAttribute] | None = None,
) -> tuple[int, ...]:
    """Exclude lexical documentation/imports, preserving complete executable literal payloads."""
    code = mask_rust_non_code(source) if masked is None else masked
    parsed_attributes = rust_attributes(source, masked=code) if attributes is None else attributes
    excluded = list(rust_import_ranges(source, masked=code))
    excluded.extend(
        (attribute.start_offset, attribute.end_offset + 1)
        for attribute in parsed_attributes
        if attribute.name == "doc"
    )
    literals: list[tuple[int, int]] = []
    for offset, ending, kind in _non_code_spans(source):
        (excluded if kind == "comment" else literals).append((offset, ending))
    return lexical_code_line_numbers(source, excluded, literals)


def _body_delimiter(source: str, start: int) -> int | None:
    parentheses = 0
    brackets = 0
    for offset in range(start, len(source)):
        character = source[offset]
        if character == "(":
            parentheses += 1
        elif character == ")" and parentheses:
            parentheses -= 1
        elif character == "[":
            brackets += 1
        elif character == "]" and brackets:
            brackets -= 1
        elif not parentheses and not brackets and character in "{;":
            return offset
    return None


def _span(source: str, match: re.Match[str], kind: str, name: str) -> RustSourceSpan | None:
    body_offset = _body_delimiter(source, match.end())
    if body_offset is None:
        return None
    end_offset = (
        matching_delimiter(source, body_offset, "{", "}")
        if source[body_offset] == "{"
        else body_offset
    )
    if end_offset is None:
        return None
    line_number = _line(source, match.start())
    return RustSourceSpan(
        kind,
        name,
        match.start(),
        body_offset,
        end_offset,
        line_number,
        _line(source, end_offset) - line_number + 1,
        0,
    )


def _own_body(masked: str, span: RustSourceSpan, spans: Sequence[RustSourceSpan]) -> str:
    characters = list(masked[span.body_offset + 1 : span.end_offset])
    nested_functions = (
        nested
        for nested in spans
        if nested.kind == "function" and span.start_offset < nested.start_offset < span.end_offset
    )
    for nested in nested_functions:
        start = max(0, nested.start_offset - span.body_offset - 1)
        end = min(len(characters), nested.end_offset - span.body_offset)
        _mask_range(characters, start, end)
    return "".join(characters)


def rust_source_spans(masked_source: str) -> tuple[RustSourceSpan, ...]:
    """Return deterministic function, type, impl, and module spans."""

    function_spans = [
        span
        for match in _FUNCTION.finditer(masked_source)
        if (span := _span(masked_source, match, "function", match.group("name"))) is not None
    ]
    type_spans = [
        span
        for match in _TYPE.finditer(masked_source)
        if (
            span := _span(
                masked_source,
                match,
                "type",
                match.group("name") or match.group("kind"),
            )
        )
        is not None
    ]
    module_spans = [
        span
        for match in _MODULE.finditer(masked_source)
        if (span := _span(masked_source, match, "module", match.group("name"))) is not None
    ]
    ordered = tuple(
        sorted(
            (*function_spans, *type_spans, *module_spans),
            key=lambda item: (item.start_offset, item.kind, item.name),
        )
    )
    return tuple(
        replace(span, complexity=1 + len(_BRANCH.findall(_own_body(masked_source, span, ordered))))
        if span.kind == "function"
        else span
        for span in ordered
    )


def rust_attributes(source: str, *, masked: str | None = None) -> tuple[RustAttribute, ...]:
    code_mask = mask_rust_non_code(source) if masked is None else masked
    starts = tuple(_ATTRIBUTE_START.finditer(code_mask))
    if not starts:
        return ()
    visible_literals = mask_rust_non_code(source, preserve_literals=True)
    attributes: list[RustAttribute] = []
    line_number = 1
    previous_offset = 0
    for match in starts:
        start = match.start()
        opening = code_mask.find("[", start, match.end())
        ending = matching_delimiter(code_mask, opening, "[", "]")
        if ending is None:
            continue
        code = visible_literals[start : ending + 1]
        name_match = _ATTRIBUTE_NAME.match(code)
        if name_match is not None:
            line_number += source.count("\n", previous_offset, start)
            previous_offset = start
            attributes.append(
                RustAttribute(
                    name_match.group("name"),
                    source[start : ending + 1],
                    code,
                    start,
                    ending,
                    line_number,
                )
            )
    return tuple(attributes)


def attributes_before(
    source: str,
    start_offset: int,
    *,
    masked: str | None = None,
    attributes: Sequence[RustAttribute] | None = None,
) -> tuple[RustAttribute, ...]:
    code_mask = mask_rust_non_code(source) if masked is None else masked
    parsed_attributes = (
        rust_attributes(source, masked=code_mask) if attributes is None else attributes
    )
    selected: list[RustAttribute] = []
    cursor = start_offset
    index = bisect_left(parsed_attributes, start_offset, key=lambda item: item.start_offset)
    for offset in range(index - 1, -1, -1):
        attribute = parsed_attributes[offset]
        if attribute.end_offset >= cursor:
            continue
        if code_mask[attribute.end_offset + 1 : cursor].strip():
            break
        selected.append(attribute)
        cursor = attribute.start_offset
    return tuple(reversed(selected))


__all__ = [
    "RustAttribute",
    "RustSourceSpan",
    "attributes_before",
    "mask_rust_non_code",
    "rust_attributes",
    "rust_code_line_numbers",
    "rust_import_ranges",
    "rust_source_spans",
]
