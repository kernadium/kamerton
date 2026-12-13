"""Lexical scanning of C# method, interface, operator, constructor, and fallback headers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..source_audit.source_audit_spans import matching_delimiter

_ACCESSIBILITY_MODIFIERS = frozenset({"public", "private", "protected", "internal"})
_CONSTRUCTOR_MODIFIERS = _ACCESSIBILITY_MODIFIERS | {"static", "unsafe", "extern", "partial"}
_METHOD_MODIFIERS = _CONSTRUCTOR_MODIFIERS | {
    "sealed",
    "virtual",
    "override",
    "abstract",
    "async",
    "new",
    "readonly",
    "ref",
    "scoped",
}
_EXPRESSION_CONTROL_KEYWORDS = frozenset(
    {"delegate", "sizeof", "typeof", "nameof", "default", "checked", "unchecked"}
)
_STATEMENT_KEYWORDS = frozenset(
    {
        "return",
        "throw",
        "yield",
        "await",
        "if",
        "else",
        "for",
        "foreach",
        "while",
        "switch",
        "catch",
        "lock",
        "using",
        "fixed",
        "case",
        "goto",
        "try",
        "finally",
        "do",
        "class",
        "struct",
        "interface",
        "record",
        "enum",
        "namespace",
        "where",
        "when",
        "var",
        "event",
        "operator",
        "implicit",
        "explicit",
        "this",
        "base",
        "true",
        "false",
        "null",
        "stackalloc",
        "is",
        "as",
        "in",
        "out",
        "params",
        "break",
        "continue",
    }
)
_NON_NAME_KEYWORDS = _METHOD_MODIFIERS | _EXPRESSION_CONTROL_KEYWORDS | _STATEMENT_KEYWORDS
_NON_DECLARATION_KEYWORDS = re.compile(
    r"\b(?:new|class|struct|interface|record|return|throw|yield|await|var|"
    r"if|for|foreach|while|using|lock|fixed|catch|switch|case|is|when)\b"
)
_LINE_START = re.compile(r"^[ \t]*", re.MULTILINE)
_OPEN_PAREN = re.compile(r"\(")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ARRAY_SUFFIX = re.compile(r"\[[ \t,]*\]")
_GENERIC_PARAMETERS = re.compile(r"<[^;{}()\r\n]*>")
_OPERATOR_SYMBOL = re.compile(
    r"(?:checked[ \t]+)?(?:>>>|<<|>>|==|!=|<=|>=|\+\+|--|[+\-*/%&|^~!<>]|true|false)"
)
_CHECKED_PREFIX = re.compile(r"checked[ \t\r\n]+")
_CONSTRUCTOR_INIT = re.compile(r":[ \t\r\n]*(?:base|this)[ \t\r\n]*\(")
_WHERE_KEYWORD = re.compile(r"where\b")
_WHEN_KEYWORD = re.compile(r"when\b")
_TRAILING_MEMBER_NAME = re.compile(r"(~?[A-Za-z_][A-Za-z0-9_]*)[ \t]*(?:<[^;{}()\r\n]*>)?[ \t]*$")


@dataclass(frozen=True, slots=True)
class CSharpMethodHeader:
    """One C# method, operator, constructor, or fallback block header in masked source."""

    start_offset: int
    name: str
    opening_paren: int


def _skip_whitespace(source: str, position: int) -> int:
    while position < len(source) and source[position] in " \t\r\n":
        position += 1
    return position


def _skip_horizontal(source: str, position: int) -> int:
    while position < len(source) and source[position] in " \t":
        position += 1
    return position


def _skip_attributes(source: str, position: int) -> int:
    while position < len(source) and source[position] == "[":
        closing = matching_delimiter(source, position, "[", "]")
        if closing is None:
            return position
        position = _skip_horizontal(source, closing + 1)
    return position


def _skip_leading_attributes(source: str, position: int) -> int | None:
    position = _skip_whitespace(source, position)
    while position < len(source) and source[position] == "[":
        closing = matching_delimiter(source, position, "[", "]")
        if closing is None:
            return None
        position = _skip_whitespace(source, closing + 1)
    return position


def _matching_angle(source: str, opening: int) -> int | None:
    depth = 0
    paren = 0
    bracket = 0
    for offset in range(opening, len(source)):
        character = source[offset]
        if character in ";{}":
            return None
        if character in "([":
            paren += int(character == "(")
            bracket += int(character == "[")
        elif character in ")]":
            paren -= int(character == ")")
            bracket -= int(character == "]")
            if paren < 0 or bracket < 0:
                return None
        elif paren == 0 and bracket == 0 and character in "<>":
            depth += 1 if character == "<" else -1
            if depth == 0:
                return offset
    return None


def _is_tuple_type(source: str, opening: int, closing: int) -> bool:
    paren = 0
    angle = 0
    bracket = 0
    has_comma = False
    for offset in range(opening + 1, closing):
        character = source[offset]
        if character in ";{}=":
            return False
        if character in "([<":
            paren += int(character == "(")
            bracket += int(character == "[")
            angle += int(character == "<")
        elif character in ")]>":
            paren -= int(character == ")")
            bracket -= int(character == "]")
            angle -= int(character == ">")
            if paren < 0 or angle < 0 or bracket < 0:
                return False
        elif character == "," and paren == 0 and angle == 0 and bracket == 0:
            has_comma = True
    return has_comma and paren == 0 and angle == 0 and bracket == 0


def _valid_generic_arguments(source: str, start: int, end: int) -> bool:
    open_parens: list[int] = []
    for offset in range(start, end):
        character = source[offset]
        if character == "(":
            open_parens.append(offset)
        elif character == ")" and not _is_tuple_type(source, open_parens.pop(), offset):
            return False
    return True


def _consume_type_suffixes(source: str, position: int) -> int | None:
    while position < len(source):
        if source[position] in "?*":
            position += 1
        elif source[position] == "[":
            suffix = _ARRAY_SUFFIX.match(source, position)
            if suffix is None:
                return None
            position = suffix.end()
        else:
            break
    return position


def _consume_qualified_identifier(source: str, position: int) -> tuple[str, int] | None:
    head = _IDENTIFIER.match(source, position)
    if head is None or head.group() in _NON_NAME_KEYWORDS:
        return None
    position = head.end()
    if not source.startswith("::", position):
        return head.group(), position
    qualified = _IDENTIFIER.match(source, position + 2)
    if qualified is None or qualified.group() in _NON_NAME_KEYWORDS:
        return None
    return qualified.group(), qualified.end()


def _scan_named_type(source: str, position: int) -> int | None:
    head = _consume_qualified_identifier(source, position)
    if head is None:
        return None
    _, position = head
    while position < len(source):
        if source[position] == "<":
            closing = _matching_angle(source, position)
            if closing is None or not _valid_generic_arguments(source, position + 1, closing):
                return None
            position = closing + 1
        elif source[position] == ".":
            member = _IDENTIFIER.match(source, position + 1)
            if member is None:
                return None
            position = member.end()
        else:
            break
    return position


def _scan_type_reference(source: str, position: int) -> int | None:
    if position >= len(source):
        return None
    if source[position] == "(":
        closing = matching_delimiter(source, position, "(", ")")
        if closing is None or not _is_tuple_type(source, position, closing):
            return None
        end = closing + 1
    else:
        named_end = _scan_named_type(source, position)
        if named_end is None:
            return None
        end = named_end
    return _consume_type_suffixes(source, end)


def _scan_modifiers(source: str, position: int) -> tuple[int, bool]:
    saw_constructor_modifier = False
    while True:
        token = _IDENTIFIER.match(source, position)
        if token is None or token.group() not in _METHOD_MODIFIERS:
            return position, saw_constructor_modifier
        after = token.end()
        if after >= len(source) or source[after] not in " \t\r\n":
            return position, saw_constructor_modifier
        saw_constructor_modifier = (
            saw_constructor_modifier or token.group() in _CONSTRUCTOR_MODIFIERS
        )
        position = _skip_whitespace(source, after)


def _scan_method_name(source: str, position: int) -> tuple[str, int] | None:
    head = _consume_qualified_identifier(source, position)
    if head is None:
        return None
    last_name, position = head
    while position < len(source):
        if source[position] == "<":
            closing = _matching_angle(source, position)
            dot_pos = _skip_whitespace(source, closing + 1) if closing is not None else -1
            if dot_pos < 0 or dot_pos >= len(source) or source[dot_pos] != ".":
                break
            position = dot_pos
        elif source[position] == ".":
            member = _IDENTIFIER.match(source, position + 1)
            if member is None or member.group() in _NON_NAME_KEYWORDS:
                return None
            last_name = member.group()
            position = member.end()
        else:
            break
    return last_name, position


def _scan_conversion_operator(
    source: str, line_start: int, position: int
) -> CSharpMethodHeader | None:
    kind = _IDENTIFIER.match(source, position)
    if kind is None or kind.group() not in {"implicit", "explicit"}:
        return None
    op_kw = _IDENTIFIER.match(source, _skip_whitespace(source, kind.end()))
    if op_kw is None or op_kw.group() != "operator":
        return None
    target_pos = _skip_whitespace(source, op_kw.end())
    checked_match = _CHECKED_PREFIX.match(source, target_pos)
    suffix = " checked" if checked_match is not None else ""
    if checked_match is not None:
        target_pos = checked_match.end()
    target_end = _scan_type_reference(source, target_pos)
    if target_end is None:
        return None
    open_pos = _skip_horizontal(source, target_end)
    if open_pos < len(source) and source[open_pos] == "(":
        return CSharpMethodHeader(line_start, f"{kind.group()} operator{suffix}", open_pos)
    return None


def _scan_symbol_operator(source: str, line_start: int, position: int) -> CSharpMethodHeader | None:
    op_kw = _IDENTIFIER.match(source, position)
    if op_kw is None or op_kw.group() != "operator":
        return None
    sym = _OPERATOR_SYMBOL.match(source, _skip_horizontal(source, op_kw.end()))
    if sym is None:
        return None
    open_pos = _skip_horizontal(source, sym.end())
    if open_pos < len(source) and source[open_pos] == "(":
        symbol = " ".join(sym.group().split())
        return CSharpMethodHeader(line_start, f"operator {symbol}", open_pos)
    return None


def _scan_constructor_header(
    source: str, line_start: int, position: int
) -> CSharpMethodHeader | None:
    name_match = _IDENTIFIER.match(source, position)
    if name_match is None or name_match.group() in _NON_NAME_KEYWORDS:
        return None
    open_pos = _skip_horizontal(source, name_match.end())
    if open_pos < len(source) and source[open_pos] == "(":
        return CSharpMethodHeader(line_start, name_match.group(), open_pos)
    return None


def _scan_named_method_at(
    source: str, line_start: int, name_position: int
) -> CSharpMethodHeader | None:
    parsed_name = _scan_method_name(source, name_position)
    if parsed_name is None:
        return None
    name, after_name = parsed_name
    after_name = _skip_horizontal(source, after_name)
    if after_name < len(source) and source[after_name] == "<":
        generics = _GENERIC_PARAMETERS.match(source, after_name)
        if generics is None:
            return None
        after_name = _skip_horizontal(source, generics.end())
    if after_name < len(source) and source[after_name] == "(":
        return CSharpMethodHeader(line_start, name, after_name)
    return None


def _scan_method_header_at(source: str, line_start: int) -> CSharpMethodHeader | None:
    indent_end = _skip_horizontal(source, line_start)
    if indent_end >= len(source) or source[indent_end] in "\r\n":
        return None
    after_attrs = _skip_attributes(source, indent_end)
    had_attribute = after_attrs > indent_end
    position, saw_constructor_modifier = _scan_modifiers(source, after_attrs)
    header = _scan_conversion_operator(source, line_start, position)
    if header is None and (had_attribute or saw_constructor_modifier):
        header = _scan_constructor_header(source, line_start, position)
    if header is not None:
        return header
    type_end = _scan_type_reference(source, position)
    if type_end is None or type_end >= len(source) or source[type_end] not in " \t\r\n":
        return None
    after_type = _skip_whitespace(source, type_end)
    return _scan_symbol_operator(source, line_start, after_type) or _scan_named_method_at(
        source, line_start, after_type
    )


def _fallback_member_name(stmt_prefix: str) -> str | None:
    if (
        not stmt_prefix
        or "=" in stmt_prefix
        or _NON_DECLARATION_KEYWORDS.search(stmt_prefix) is not None
    ):
        return None
    name_match = _TRAILING_MEMBER_NAME.search(stmt_prefix)
    if name_match is None:
        return "<member>"
    return None if name_match.group(1) in _EXPRESSION_CONTROL_KEYWORDS else name_match.group(1)


def _is_pattern_arm_or_unclosed_body(source: str, body_open: int) -> bool:
    body_close = matching_delimiter(source, body_open, "{", "}")
    if body_close is None:
        return True
    after_body = _skip_whitespace(source, body_close + 1)
    return (
        source.startswith("=>", after_body) or _WHEN_KEYWORD.match(source, after_body) is not None
    )


def _fallback_header_at(
    source: str, open_paren: int, measured_body_offsets: frozenset[int]
) -> CSharpMethodHeader | None:
    closing = matching_delimiter(source, open_paren, "(", ")")
    if closing is None:
        return None
    located = method_body_delimiter(source, closing)
    if (
        located is None
        or located[0] != "{"
        or located[1] in measured_body_offsets
        or _is_pattern_arm_or_unclosed_body(source, located[1])
    ):
        return None
    stmt_start = max(
        source.rfind(";", 0, open_paren),
        source.rfind("{", 0, open_paren),
        source.rfind("}", 0, open_paren),
    )
    decl_pos = _skip_leading_attributes(source, stmt_start + 1)
    if decl_pos is None:
        return None
    name = _fallback_member_name(source[decl_pos:open_paren].strip())
    if name is None:
        return None
    decl_line_start = source.rfind("\n", 0, decl_pos) + 1
    return CSharpMethodHeader(decl_line_start, name, open_paren)


def method_body_delimiter(source: str, closing_paren: int) -> tuple[str, int] | None:
    """Locate a method or constructor's body delimiter after its parameter list.

    Skips constructor initializers (`: base(...)` / `: this(...)`) and `where`
    constraints so lambdas inside initializers never truncate the real body.
    """
    position = _skip_whitespace(source, closing_paren + 1)
    init_match = _CONSTRUCTOR_INIT.match(source, position)
    if init_match is not None:
        init_close = matching_delimiter(source, init_match.end() - 1, "(", ")")
        if init_close is None:
            return None
        position = _skip_whitespace(source, init_close + 1)
    if position < len(source) and _WHERE_KEYWORD.match(source, position) is not None:
        delimiter = re.search(r"=>|[;{]", source[position:])
        return (delimiter.group(), position + delimiter.start()) if delimiter else None
    if source.startswith("=>", position):
        return "=>", position
    if position < len(source) and source[position] in "{;":
        return source[position], position
    return None


def csharp_method_headers(masked_source: str) -> tuple[CSharpMethodHeader, ...]:
    """Return C# method, explicit-interface, operator, and constructor headers."""
    headers: list[CSharpMethodHeader] = []
    for match in _LINE_START.finditer(masked_source):
        header = _scan_method_header_at(masked_source, match.start())
        if header is not None:
            headers.append(header)
    return tuple(headers)


def unmeasured_method_headers(
    masked_source: str, measured_body_offsets: frozenset[int]
) -> tuple[CSharpMethodHeader, ...]:
    """Return fallback headers for block-bodied member shapes missed by header scanning."""
    headers: list[CSharpMethodHeader] = []
    for match in _OPEN_PAREN.finditer(masked_source):
        header = _fallback_header_at(masked_source, match.start(), measured_body_offsets)
        if header is not None:
            headers.append(header)
    return tuple(headers)


__all__ = [
    "CSharpMethodHeader",
    "csharp_method_headers",
    "method_body_delimiter",
    "unmeasured_method_headers",
]
