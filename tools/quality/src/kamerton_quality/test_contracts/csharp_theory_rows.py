"""Row-expression and block extraction for labeled xUnit v3 Theory data sources."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..source_audit.source_audit_spans import matching_delimiter

_TYPE_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.,?[] \t\r\n:"
)
_REGULAR_STRING = re.compile(r'"((?:\\.|[^"\\\r\n])*)"\Z')
_VERBATIM_STRING = re.compile(r'@"((?:""|[^"\r\n])*)"\Z')
_NAMED_ASSIGNMENT = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(?P<value>[\s\S]*)\Z")
_FORBIDDEN_CONTROL_FLOW = re.compile(r"\b(?:if|else|for|foreach|while|do|switch|try|catch|goto)\b")
_THEORY_DATA_ROW_CONTAINER_PREFIXES = (
    "IEnumerable<",
    "IReadOnlyList<",
    "IReadOnlyCollection<",
    "IList<",
    "ICollection<",
    "List<",
)
_THEORY_DATA_ROW_PREFIX = re.compile(r"new\s+(?:global::)?(?:Xunit\.)?TheoryDataRow\b")
_TARGET_TYPED_NEW = re.compile(r"new\s*(?=[({])")
_NEW_COLLECTION_HEAD = re.compile(
    r"new(?:\s+(?P<created>[A-Za-z_][A-Za-z0-9_.:<>, \t\[\]]*?))?\s*(?=[(\[{])"
)
_LOCAL_THEORY_DATA_DECL = re.compile(
    r"^(?P<decl_type>var|(?:global::)?(?:Xunit\.)?TheoryData\s*<[^;{}()]+>)\s+"
    r"(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(?P<init>[\s\S]+)$"
)
_EMPTY_THEORY_DATA_NEW = re.compile(
    r"new(?:\s+(?:global::)?(?:Xunit\.)?TheoryData\s*<[^;{}()]+>)?\s*\(\s*\)\Z"
)
_GET_ENUMERATOR_CALL = re.compile(r"\.GetEnumerator\s*\(\s*\)\Z")
_RETURN_PREFIX = re.compile(r"return\b")
_YIELD_RETURN_PREFIX = re.compile(r"yield\s+return\b")
_MIN_BUILDER_STATEMENTS = 2


def matching_generic_close(masked: str, opening: int) -> int | None:
    """Return the matching ``>`` of a C# generic type list, or ``None`` if not generic syntax."""
    if opening >= len(masked) or masked[opening] != "<":
        return None
    depth = 0
    for offset in range(opening, len(masked)):
        character = masked[offset]
        if character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
            if depth == 0:
                return offset
        elif character not in _TYPE_CHARS:
            return None
    return None


def split_top_level(source: str, masked: str, delimiter: str = ",") -> tuple[tuple[str, str], ...]:
    """Split ``source``/``masked`` on top-level ``delimiter``, preserving brackets and generics."""
    parts: list[tuple[str, str]] = []
    start = 0
    depth = 0
    offset = 0
    length = len(masked)
    while offset < length:
        character = masked[offset]
        if character in "([{":
            depth += 1
        elif character in ")]}" and depth > 0:
            depth -= 1
        elif character == "<" and depth == 0:
            generic_close = matching_generic_close(masked, offset)
            if generic_close is not None:
                offset = generic_close + 1
                continue
        elif character == delimiter and depth == 0:
            parts.append((source[start:offset], masked[start:offset]))
            start = offset + 1
        offset += 1
    parts.append((source[start:], masked[start:]))
    return tuple(parts)


def trim_slice(source: str, masked: str) -> tuple[str, str]:
    """Strip outer whitespace and C# comments from a paired ``(source, masked)`` slice."""
    start = 0
    end = len(source)
    while start < end:
        if source[start].isspace():
            start += 1
        elif source.startswith("//", start) and masked[start] == " ":
            newline = source.find("\n", start, end)
            start = end if newline < 0 else newline + 1
        elif source.startswith("/*", start) and masked[start] == " ":
            closing = source.find("*/", start + 2, end)
            if closing < 0:
                break
            start = closing + 2
        else:
            break
    while end > start:
        if source[end - 1].isspace():
            end -= 1
        elif source.endswith("*/", start, end) and masked[end - 1] == " ":
            opening = source.rfind("/*", start, end - len("*/"))
            if opening < 0:
                break
            end = opening
        else:
            break
    return (source[start:end], masked[start:end])


def unwrap_parentheses(source: str, masked: str) -> tuple[str, str]:
    """Peel balanced outer parentheses from a paired ``(source, masked)`` expression."""
    src, msk = trim_slice(source, masked)
    while msk.startswith("(") and matching_delimiter(msk, 0, "(", ")") == len(msk) - 1:
        src, msk = trim_slice(src[1:-1], msk[1:-1])
    return (src, msk)


def decode_csharp_label(raw_expression: str) -> str | None:
    """Decode a non-empty, non-whitespace regular or verbatim C# string literal."""
    text = raw_expression.strip()
    regular = _REGULAR_STRING.fullmatch(text)
    if regular is not None:
        decoded = regular.group(1)
        return decoded if decoded.strip() else None
    verbatim = _VERBATIM_STRING.fullmatch(text)
    if verbatim is not None:
        decoded = verbatim.group(1).replace('""', '"')
        return decoded if decoded.strip() else None
    return None


def skip_spaces(text: str, cursor: int) -> int:
    """Advance ``cursor`` past ASCII/Unicode whitespace."""
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


def _strip_type_qualifiers(raw_type: str) -> str:
    cleaned = re.sub(r"\s+", "", raw_type.strip())
    for prefix in ("global::", "System.Collections.Generic.", "Xunit."):
        cleaned = cleaned.replace(prefix, "")
    return cleaned


def _allows_target_typed_row(target_type: str) -> bool:
    cleaned = _strip_type_qualifiers(target_type)
    if cleaned.endswith("[]") and cleaned.startswith("TheoryDataRow"):
        return True
    for prefix in _THEORY_DATA_ROW_CONTAINER_PREFIXES:
        if cleaned.startswith(prefix) and cleaned.endswith(">"):
            inner = cleaned[len(prefix) : -1]
            return inner == "TheoryDataRow" or inner.startswith("TheoryDataRow<")
    return False


def _is_admitted_row_container_type(target_type: str) -> bool:
    cleaned = _strip_type_qualifiers(target_type)
    if cleaned.startswith("TheoryData<") and cleaned.endswith(">"):
        return True
    if cleaned in {"ITheoryDataRow[]", "TheoryDataRow[]"} or (
        cleaned.endswith("[]") and cleaned.startswith("TheoryDataRow<")
    ):
        return True
    for prefix in _THEORY_DATA_ROW_CONTAINER_PREFIXES:
        if cleaned.startswith(prefix) and cleaned.endswith(">"):
            inner = cleaned[len(prefix) : -1]
            return inner in {"ITheoryDataRow", "TheoryDataRow"} or inner.startswith(
                "TheoryDataRow<"
            )
    return False


def _extract_initializer_label(init_src: str, init_msk: str) -> str | None:
    parts = split_top_level(init_src, init_msk)
    labels: list[str] = []
    for index, (part_src, part_msk) in enumerate(parts):
        trimmed_src, trimmed_msk = trim_slice(part_src, part_msk)
        if not trimmed_src:
            if index == len(parts) - 1:
                continue
            return None
        assignment = _NAMED_ASSIGNMENT.fullmatch(trimmed_msk)
        if assignment is None:
            return None
        if assignment.group("name") != "Label":
            continue
        decoded = decode_csharp_label(trimmed_src[assignment.start("value") :])
        if decoded is None:
            return None
        labels.append(decoded)
    return labels[0] if len(labels) == 1 else None


def _row_after_new_head(msk: str, *, allow_target_typed_new: bool) -> int | None:
    explicit = _THEORY_DATA_ROW_PREFIX.match(msk)
    if explicit is not None:
        cursor = skip_spaces(msk, explicit.end())
        if cursor < len(msk) and msk[cursor] == "<":
            close_angle = matching_generic_close(msk, cursor)
            if close_angle is None:
                return None
            cursor = skip_spaces(msk, close_angle + 1)
        return cursor
    if allow_target_typed_new and (target_new := _TARGET_TYPED_NEW.match(msk)) is not None:
        return target_new.end()
    return None


def extract_row_label(source: str, masked: str, *, allow_target_typed_new: bool) -> str | None:
    """Extract the unique literal ``Label`` from one explicit ``TheoryDataRow`` construction."""
    src, msk = unwrap_parentheses(source, masked)
    cursor = _row_after_new_head(msk, allow_target_typed_new=allow_target_typed_new)
    if cursor is None:
        return None
    if cursor < len(msk) and msk[cursor] == "(":
        closing_paren = matching_delimiter(msk, cursor, "(", ")")
        if closing_paren is None:
            return None
        cursor = skip_spaces(msk, closing_paren + 1)
    if cursor >= len(msk) or msk[cursor] != "{":
        return None
    closing_brace = matching_delimiter(msk, cursor, "{", "}")
    if closing_brace is None or msk[closing_brace + 1 :].strip():
        return None
    return _extract_initializer_label(
        src[cursor + 1 : closing_brace], msk[cursor + 1 : closing_brace]
    )


def extract_labels_from_row_items(
    items_src: str, items_msk: str, *, allow_target_typed_new: bool
) -> tuple[str, ...] | None:
    """Extract labels from a comma-separated sequence of ``TheoryDataRow`` expressions."""
    parts = split_top_level(items_src, items_msk)
    labels: list[str] = []
    for index, (part_src, part_msk) in enumerate(parts):
        trimmed_src, trimmed_msk = trim_slice(part_src, part_msk)
        if not trimmed_src:
            if index == len(parts) - 1:
                continue
            return None
        label = extract_row_label(
            trimmed_src, trimmed_msk, allow_target_typed_new=allow_target_typed_new
        )
        if label is None:
            return None
        labels.append(label)
    return tuple(labels) if labels else None


def _consume_optional_brackets(msk: str, cursor: int) -> int | None:
    if cursor < len(msk) and msk[cursor] == "[":
        close_bracket = matching_delimiter(msk, cursor, "[", "]")
        return None if close_bracket is None else skip_spaces(msk, close_bracket + 1)
    return cursor


def _consume_new_ctor_and_init(
    src: str, msk: str, cursor: int, *, allow_target_typed: bool
) -> tuple[str, ...] | None:
    labels: list[str] = []
    if cursor < len(msk) and msk[cursor] == "(":
        close_paren = matching_delimiter(msk, cursor, "(", ")")
        if close_paren is None:
            return None
        inner_src, inner_msk = trim_slice(
            src[cursor + 1 : close_paren], msk[cursor + 1 : close_paren]
        )
        if inner_src:
            ctor_labels = extract_labels_from_row_items(
                inner_src,
                inner_msk,
                allow_target_typed_new=allow_target_typed,
            )
            if ctor_labels is None:
                return None
            labels.extend(ctor_labels)
        cursor = skip_spaces(msk, close_paren + 1)
    if cursor < len(msk) and msk[cursor] == "{":
        close_brace = matching_delimiter(msk, cursor, "{", "}")
        if close_brace is None or msk[close_brace + 1 :].strip():
            return None
        init_labels = extract_labels_from_row_items(
            src[cursor + 1 : close_brace],
            msk[cursor + 1 : close_brace],
            allow_target_typed_new=allow_target_typed,
        )
        if init_labels is None:
            return None
        labels.extend(init_labels)
        return tuple(labels)
    return tuple(labels) if labels and not msk[cursor:].strip() else None


def _extract_new_collection_labels(src: str, msk: str, target_type: str) -> tuple[str, ...] | None:
    match = _NEW_COLLECTION_HEAD.match(msk)
    if match is None:
        return None
    created_raw = (match.group("created") or "").strip()
    effective_type = created_raw if created_raw and created_raw != "[]" else target_type
    if created_raw != "[]" and not _is_admitted_row_container_type(effective_type):
        return None
    cursor = _consume_optional_brackets(msk, match.end())
    if cursor is None:
        return None
    return _consume_new_ctor_and_init(
        src, msk, cursor, allow_target_typed=_allows_target_typed_row(effective_type)
    )


def extract_labels_from_expression(
    source: str, masked: str, target_type: str
) -> tuple[str, ...] | None:
    """Extract row labels from an admitted C# collection expression or ``new`` initializer."""
    src, msk = unwrap_parentheses(source, masked)
    if not msk:
        return None
    if msk.startswith("["):
        closing = matching_delimiter(msk, 0, "[", "]")
        if closing is None or msk[closing + 1 :].strip():
            return None
        return extract_labels_from_row_items(
            src[1:closing],
            msk[1:closing],
            allow_target_typed_new=_allows_target_typed_row(target_type),
        )
    return _extract_new_collection_labels(src, msk, target_type)


def split_top_level_statements(source: str, masked: str) -> tuple[tuple[str, str], ...] | None:
    """Split a control-flow-free C# block into its top-level semicolon statements."""
    if _FORBIDDEN_CONTROL_FLOW.search(masked) is not None:
        return None
    statements: list[tuple[str, str]] = []
    start = 0
    depth = 0
    for offset, character in enumerate(masked):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif character == ";" and depth == 0:
            stmt_src, stmt_msk = trim_slice(source[start:offset], masked[start:offset])
            if not stmt_msk:
                return None
            statements.append((stmt_src, stmt_msk))
            start = offset + 1
    if depth != 0 or masked[start:].strip():
        return None
    return tuple(statements)


def strip_enumerator_suffix(
    expr_src: str, expr_msk: str, *, returns_enumerator: bool
) -> tuple[str, str] | None:
    """Remove required trailing ``.GetEnumerator()`` when auditing an enumerator method."""
    if not returns_enumerator:
        return (expr_src, expr_msk)
    match = _GET_ENUMERATOR_CALL.search(expr_msk)
    if match is None:
        return None
    return trim_slice(expr_src[: match.start()], expr_msk[: match.start()])


def _parse_builder_declaration(decl_src: str, decl_msk: str) -> tuple[str, list[str]] | None:
    decl_match = _LOCAL_THEORY_DATA_DECL.fullmatch(decl_msk)
    if decl_match is None:
        return None
    var_name = decl_match.group("var")
    decl_type = decl_match.group("decl_type")
    init_start = decl_match.start("init")
    init_src, init_msk = trim_slice(decl_src[init_start:], decl_msk[init_start:])
    if _EMPTY_THEORY_DATA_NEW.fullmatch(init_msk) is not None:
        if decl_type == "var" and "TheoryData" not in init_msk:
            return None
        return (var_name, [])
    init_labels = extract_labels_from_expression(init_src, init_msk, decl_type)
    return None if init_labels is None else (var_name, list(init_labels))


def _extract_builder_add_label(
    stmt_src: str, stmt_msk: str, add_prefix: re.Pattern[str]
) -> str | None:
    add_match = add_prefix.match(stmt_msk)
    if add_match is None:
        return None
    closing = matching_delimiter(stmt_msk, add_match.end() - 1, "(", ")")
    if closing is None or stmt_msk[closing + 1 :].strip():
        return None
    return extract_row_label(
        stmt_src[add_match.end() : closing],
        stmt_msk[add_match.end() : closing],
        allow_target_typed_new=False,
    )


def _extract_builder_block_labels(
    statements: Sequence[tuple[str, str]], *, returns_enumerator: bool
) -> tuple[str, ...] | None:
    if len(statements) < _MIN_BUILDER_STATEMENTS:
        return None
    parsed_decl = _parse_builder_declaration(*statements[0])
    if parsed_decl is None:
        return None
    var_name, labels = parsed_decl
    add_prefix = re.compile(rf"^{re.escape(var_name)}\.Add\s*\(")
    for stmt_src, stmt_msk in statements[1:-1]:
        label = _extract_builder_add_label(stmt_src, stmt_msk, add_prefix)
        if label is None:
            return None
        labels.append(label)
    ret_match = _RETURN_PREFIX.match(statements[-1][1])
    if ret_match is None:
        return None
    stripped = strip_enumerator_suffix(
        statements[-1][0][ret_match.end() :].strip(),
        statements[-1][1][ret_match.end() :].strip(),
        returns_enumerator=returns_enumerator,
    )
    return tuple(labels) if labels and stripped is not None and stripped[1] == var_name else None


def _extract_yield_block_labels(
    statements: Sequence[tuple[str, str]], return_type: str
) -> tuple[str, ...] | None:
    allow_target_typed = _allows_target_typed_row(
        return_type.replace("IEnumerator<", "IEnumerable<")
    )
    labels: list[str] = []
    for stmt_src, stmt_msk in statements:
        prefix = _YIELD_RETURN_PREFIX.match(stmt_msk)
        if prefix is None:
            return None
        label = extract_row_label(
            stmt_src[prefix.end() :],
            stmt_msk[prefix.end() :],
            allow_target_typed_new=allow_target_typed,
        )
        if label is None:
            return None
        labels.append(label)
    return tuple(labels) if labels else None


def extract_labels_from_block(
    source: str, masked: str, return_type: str, *, returns_enumerator: bool = False
) -> tuple[str, ...] | None:
    """Extract row labels from an admitted return, yield-return, or TheoryData builder block."""
    statements = split_top_level_statements(source, masked)
    if not statements:
        return None
    if len(statements) == 1 and (ret := _RETURN_PREFIX.match(statements[0][1])) is not None:
        expr = strip_enumerator_suffix(
            statements[0][0][ret.end() :].strip(),
            statements[0][1][ret.end() :].strip(),
            returns_enumerator=returns_enumerator,
        )
        if expr is None:
            return None
        return extract_labels_from_expression(
            expr[0], expr[1], return_type.replace("IEnumerator<", "IEnumerable<")
        )
    if _YIELD_RETURN_PREFIX.match(statements[0][1]) is not None:
        return _extract_yield_block_labels(statements, return_type)
    return _extract_builder_block_labels(statements, returns_enumerator=returns_enumerator)


__all__ = [
    "decode_csharp_label",
    "extract_labels_from_block",
    "extract_labels_from_expression",
    "extract_labels_from_row_items",
    "extract_row_label",
    "matching_generic_close",
    "skip_spaces",
    "split_top_level",
    "split_top_level_statements",
    "strip_enumerator_suffix",
    "trim_slice",
    "unwrap_parentheses",
]
