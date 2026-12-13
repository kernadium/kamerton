"""Predicates for C++ declaration-surface items, used only at class/namespace scope."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ..source_audit.source_audit_cpp_scopes import (
    CPP_INTEGER_LITERAL,
    skip_cpp_angle_group,
    skip_cpp_balanced,
    strip_cpp_alignas,
    strip_cpp_declaration_prefixes,
)

_NAME = r"[A-Za-z_]\w*"
_QUALIFIED = rf"(?:::)?{_NAME}(?:\s*::\s*{_NAME})*"
_QUALIFIER_SEGMENT = rf"{_NAME}(?:\s*<[^;{{}}()]*>)?"
_QUALIFIED_TEMPLATE = rf"(?:::)?{_QUALIFIER_SEGMENT}(?:\s*::\s*{_QUALIFIER_SEGMENT})*"
_CV = r"(?:const|volatile)"
_BUILTIN = r"(?:signed|unsigned|short|long|int|char|double|float|bool|void)"
_PARAMETER_TYPE = rf"(?:{_BUILTIN}(?:\s+{_BUILTIN})*|{_QUALIFIED})"
_TYPE_ARGUMENT = rf"(?:{_CV}\s+)*{_PARAMETER_TYPE}(?:\s*[*&])*"
_TYPE_ARGUMENTS = rf"<\s*{_TYPE_ARGUMENT}(?:\s*,\s*{_TYPE_ARGUMENT})*\s*>"
_RETURN_TYPE = (
    rf"(?:{_CV}\s+)*{_PARAMETER_TYPE}(?:\s*{_TYPE_ARGUMENTS})?(?:\s+{_CV})*"
    rf"(?:\s*[*&]\s*(?:{_CV}\b\s*)?)*"
)
_USING = re.compile(
    rf"using\s+(?:namespace\s+{_QUALIFIED}"
    rf"|(?:typename\s+)?{_QUALIFIED}(?:\s*{_TYPE_ARGUMENTS})?\s*::\s*{_NAME})"
)
_TYPE_WORDS = re.compile(r"[\w\s:<>,*&~]+")
_OPERATOR_SYMBOL = (
    r"(?:(?:new|delete)\s*(?:\[\s*\])?|\(\s*\)|\[\s*\]"
    r"|<=>|<<=|>>=|->\*|==|!=|<=|>=|&&|\|\||\+\+|--|<<|>>|->"
    r"|\+=|-=|\*=|/=|%=|\^=|&=|\|=|[+\-*/%^&|~!=<>,])"
)
_OPERATOR_DECLARATOR = re.compile(rf"\boperator\s*{_OPERATOR_SYMBOL}(?=\s*\()")
_QUALIFIED_DECLARATOR = re.compile(
    rf"(?<![A-Za-z0-9_:])(?:(?P<global>::)\s*)?"
    rf"(?P<qualifier>{_QUALIFIER_SEGMENT}(?:\s*::\s*{_QUALIFIER_SEGMENT})*)"
    rf"\s*::\s*{_NAME}\Z"
)
_PARAMETER = re.compile(
    rf"(?:{_CV}\s+)*{_PARAMETER_TYPE}(?:\s*{_TYPE_ARGUMENTS})?(?:\s+{_CV})*"
    rf"(?:\s*[*&]\s*(?:{_CV}\b\s*)?)*(?:\s*\b(?P<name>{_NAME}))?"
)
_FUNCTION_SUFFIX = re.compile(
    rf"(?:\s*(?:const|volatile|noexcept|&&?))*(?:\s*->\s*{_RETURN_TYPE})?"
    r"(?:\s*(?:override|final))*"
)
_ACCESSOR = re.compile(
    rf"\s*return\s+(?P<this>this\s*->\s*)?(?P<root>{_NAME})"
    rf"(?P<tail>(?:\s*(?:\.|->)\s*{_NAME})*)\s*;\s*"
)
_FLOAT_LITERAL = (
    r"(?:[0-9][0-9']*\.[0-9']*(?:[eE][+-]?[0-9']+)?|\.[0-9']+(?:[eE][+-]?[0-9']+)?)"
    r"(?:[fFlL]{0,2})"
)
_SIMPLE_DEFAULT = re.compile(
    rf"(?:[+-]?\s*(?:{_FLOAT_LITERAL}|{CPP_INTEGER_LITERAL})"
    rf"|true|false|nullptr|\{{\s*\}}|{_QUALIFIED_TEMPLATE}\s*\{{\s*\}}"
    rf"|{_QUALIFIED}|\"[^\"\\]*\"|'[^'\\]*')"
)
_DESTRUCTOR_HEAD = re.compile(
    rf"(?:(?:virtual|inline|constexpr)\s+)*"
    rf"(?:(?P<qualifier>{_QUALIFIED_TEMPLATE})\s*::\s*)?"
    rf"~\s*(?P<name>{_NAME})\s*\(\s*(?:void\s*)?\)"
    r"(?:\s*(?:noexcept(?:\s*\([^()]*\))?|override|final))*"
)
_DISALLOWED_PARAM_KEYWORDS = re.compile(
    r"\b(?:true|false|nullptr|this|new|delete|sizeof|alignof|throw)\b"
)
_DISALLOWED_ACCESSOR_SPECIFIER = re.compile(
    r"\b(?:typedef|static_assert|return|asm|concept|using|friend)\b"
)
_NON_MEMBER_STATEMENT = re.compile(
    r"(?:using|typedef|friend|static_assert|template|return|asm|concept"
    r"|public|protected|private)\b"
)
_LEADING_SPECIFIER_WORDS = re.compile(
    r"\b(?:static|inline|constexpr|const|volatile|mutable|thread_local|extern"
    r"|struct|class|union|enum)\b"
)
_NON_MEMBER_KEYWORD = re.compile(
    r"(?:auto|bool|char|class|const|constexpr|default|delete|double|enum|extern|false"
    r"|final|float|inline|int|long|mutable|noexcept|nullptr|override|short|signed"
    r"|static|struct|true|union|unsigned|void|volatile)\Z"
)
_NON_MEMBER_ROOTS = frozenset({"true", "false", "nullptr"})
_ATTRIBUTE_CLAUSE = re.compile(r"\[\[[^\[\]]*\]\]")
_DECLTYPE_START = re.compile(r"\bdecltype\s*\(")
_OPEN_TO_CLOSE = {"<": ">", "(": ")", "[": "]", "{": "}"}
_CLOSERS = frozenset(_OPEN_TO_CLOSE.values())
_GROUP_CLOSERS = {"(": ")", "[": "]", "{": "}"}


@dataclass(frozen=True, slots=True)
class RecordMembers:
    """Data member names declared directly inside one C++ record definition."""

    fields: frozenset[str] = frozenset()
    static_fields: frozenset[str] = frozenset()


def _top_level_commas(text: str) -> list[str] | None:
    """Split text at commas outside balanced brackets; return None on imbalance."""
    parts: list[str] = []
    stack: list[str] = []
    start = 0
    for index, character in enumerate(text):
        if character in _OPEN_TO_CLOSE:
            stack.append(_OPEN_TO_CLOSE[character])
        elif character in _CLOSERS:
            if not stack or stack[-1] != character:
                return None
            stack.pop()
        elif character == "," and not stack:
            parts.append(text[start:index].strip())
            start = index + 1
    if stack:
        return None
    parts.append(text[start:].strip())
    return parts


def _split_default_assignment(part: str) -> tuple[str, str | None]:
    """Split one parameter at top-level '=' outside brackets, returning (decl, default)."""
    stack: list[str] = []
    for index, character in enumerate(part):
        if character in _OPEN_TO_CLOSE:
            stack.append(_OPEN_TO_CLOSE[character])
        elif character in _CLOSERS and stack and stack[-1] == character:
            stack.pop()
        elif character == "=" and not stack:
            return part[:index].strip(), part[index + 1 :].strip()
    return part.strip(), None


def _split_parameter_list(text: str) -> list[str] | None:
    """Split a bounded parameter list at top-level commas; return None if invalid."""
    if not text.strip():
        return []
    if _DISALLOWED_PARAM_KEYWORDS.search(text):
        return None
    parts = _top_level_commas(text)
    if parts is None or not all(_PARAMETER.fullmatch(part) for part in parts):
        return None
    return parts


def _constructor_parameter_names(text: str) -> set[str] | None:
    """Validate constructor parameters, allowing simple defaults, and return their names."""
    if not text.strip():
        return set()
    parts = _top_level_commas(text)
    if parts is None:
        return None
    names: set[str] = set()
    for part in parts:
        decl, default_value = _split_default_assignment(part)
        if default_value is not None and not _SIMPLE_DEFAULT.fullmatch(default_value):
            return None
        if _DISALLOWED_PARAM_KEYWORDS.search(decl):
            return None
        match = _PARAMETER.fullmatch(decl)
        if match is None:
            return None
        if match.group("name"):
            names.add(match.group("name"))
    return names


def _parameter_names(parts: list[str]) -> set[str]:
    names: set[str] = set()
    for part in parts:
        match = _PARAMETER.fullmatch(part)
        if match and match.group("name"):
            names.add(match.group("name"))
    return names


def _normalize_operator(head: str) -> str:
    """Replace an overloadable C++ operator name with a plain identifier before splitting on '('."""
    return _OPERATOR_DECLARATOR.sub("operator_symbol", head)


def _function_parts(head: str) -> tuple[str, list[str], str] | None:
    """Split a normalized function header into (prefix, validated_params, suffix) or None."""
    prefix, open_paren, rest = head.partition("(")
    if not open_paren:
        return None
    params_text, close_paren, suffix = rest.rpartition(")")
    if not close_paren or not _TYPE_WORDS.fullmatch(prefix):
        return None
    params = _split_parameter_list(params_text)
    if params is None or not _FUNCTION_SUFFIX.fullmatch(suffix):
        return None
    return prefix, params, suffix


def _declarator_qualifier(prefix_text: str) -> tuple[bool, tuple[str, ...]] | None:
    """Return (is_global, qualifier_segments) for a qualified declarator with a return type."""
    match = _QUALIFIED_DECLARATOR.search(prefix_text)
    if match is None or not prefix_text[: match.start()].strip():
        return None
    segments = tuple(
        re.sub(r"<.*$", "", segment).strip() for segment in match.group("qualifier").split("::")
    )
    return bool(match.group("global")), segments


def _skip_leading_clauses(head: str) -> int | None:
    cursor = 0
    while cursor < len(head):
        while cursor < len(head) and head[cursor].isspace():
            cursor += 1
        if head.startswith("[[", cursor):
            next_index = skip_cpp_balanced(head, cursor, "[", "]")
        elif match := re.match(r"template\s*<", head[cursor:]):
            next_index = skip_cpp_angle_group(head, cursor + match.end() - 1)
        elif match := re.match(r"alignas\s*\(", head[cursor:]):
            next_index = skip_cpp_balanced(head, cursor + match.end() - 1, "(", ")")
        else:
            return cursor
        if next_index is None:
            return None
        cursor = next_index
    return cursor


def _skip_to_parameter_end(head: str, cursor: int) -> int | None:
    while cursor < len(head):
        if match := re.match(r"\boperator\s*\(\s*\)", head[cursor:]):
            cursor += match.end()
            continue
        character = head[cursor]
        if character == "(":
            return skip_cpp_balanced(head, cursor, "(", ")")
        if character == "<":
            next_index = skip_cpp_angle_group(head, cursor)
            if next_index is None:
                return None
            cursor = next_index
        elif character in {"[", "{"}:
            next_index = skip_cpp_balanced(head, cursor, character, _GROUP_CLOSERS[character])
            if next_index is None:
                return None
            cursor = next_index
        else:
            cursor += 1
    return None


def constructor_initializer_colon(head: str) -> int | None:
    """Return the offset of a constructor's top-level initializer ':' in head, or None."""
    start = _skip_leading_clauses(head)
    cursor = None if start is None else _skip_to_parameter_end(head, start)
    if cursor is None:
        return None
    while cursor < len(head):
        if head.startswith("->", cursor):
            return None
        if head.startswith("::", cursor):
            cursor += 2
            continue
        character = head[cursor]
        if character == ":":
            return cursor
        if character in _GROUP_CLOSERS:
            next_index = skip_cpp_balanced(head, cursor, character, _GROUP_CLOSERS[character])
            if next_index is None:
                return None
            cursor = next_index
        else:
            cursor += 1
    return None


def _strip_decltype(text: str) -> str | None:
    while match := _DECLTYPE_START.search(text):
        end = skip_cpp_balanced(text, match.end() - 1, "(", ")")
        if end is None:
            return None
        text = text[: match.start()] + " decltype_t " + text[end:]
    return text


def _split_member_declarators(text: str) -> list[str]:
    """Split a member statement at top-level commas, discarding '= ...' / '{...}' initializers."""
    parts: list[str] = []
    start = 0
    in_initializer = False
    decl_end: int | None = None
    stack: list[str] = []
    for index, character in enumerate(text):
        if not in_initializer and not stack and character in {"=", "{"}:
            decl_end = index
            in_initializer = True
        if character in _GROUP_CLOSERS or (not in_initializer and character == "<"):
            stack.append(_OPEN_TO_CLOSE[character])
        elif stack and character == stack[-1]:
            stack.pop()
        elif character == "," and not stack:
            parts.append(text[start : index if decl_end is None else decl_end].strip())
            start = index + 1
            in_initializer = False
            decl_end = None
    parts.append(text[start : len(text) if decl_end is None else decl_end].strip())
    return parts


def _trim_top_level_suffix(text: str, marker: str) -> str:
    angle_depth = 0
    for index, character in enumerate(text):
        if character == "<":
            angle_depth += 1
        elif character == ">" and angle_depth:
            angle_depth -= 1
        elif not angle_depth and character == marker:
            if marker == ":" and (
                text.startswith("::", index) or (index > 0 and text[index - 1] == ":")
            ):
                continue
            return text[:index].strip()
    return text.strip()


def _has_top_level_paren(text: str) -> bool:
    angle_depth = 0
    for character in text:
        if character == "<":
            angle_depth += 1
        elif character == ">" and angle_depth:
            angle_depth -= 1
        elif character == "(" and not angle_depth:
            return True
    return False


def _declarator_name(part: str, *, require_type: bool) -> str | None:
    if not part or _has_top_level_paren(part):
        return None
    cleaned = _trim_top_level_suffix(_trim_top_level_suffix(part, ":"), "[")
    match = re.search(rf"\b({_NAME})\s*\Z", cleaned)
    if match is None or _NON_MEMBER_KEYWORD.fullmatch(match.group(1)):
        return None
    if require_type and not _LEADING_SPECIFIER_WORDS.sub(" ", cleaned[: match.start()]).strip():
        return None
    return match.group(1)


def extract_record_members(
    statement: str, *, require_type: bool = True
) -> tuple[bool, frozenset[str]]:
    """Extract (is_static, member_names) from one semicolon-terminated record declaration."""
    stripped = strip_cpp_alignas(_ATTRIBUTE_CLAUSE.sub(" ", statement).strip())
    if stripped is None:
        return False, frozenset()
    cleaned = _strip_decltype(stripped.strip())
    if not cleaned or _NON_MEMBER_STATEMENT.match(cleaned):
        return False, frozenset()
    declarators = _split_member_declarators(cleaned)
    if not declarators:
        return False, frozenset()
    first_name = _declarator_name(declarators[0], require_type=require_type)
    if first_name is None:
        return False, frozenset()
    names = {first_name}
    for extra in declarators[1:]:
        extra_name = _declarator_name(extra, require_type=False)
        if extra_name is not None:
            names.add(extra_name)
    is_static = bool(re.search(r"\bstatic\b", declarators[0]))
    return is_static, frozenset(names)


def is_simple_declaration(text: str, class_name: str = "") -> bool:
    """Check a complete semicolon item, never a statement from a function body."""
    head = strip_cpp_declaration_prefixes(text.removesuffix(";").strip())
    if re.match(r"using\b", head):
        return bool(_USING.fullmatch(head))
    if not head or re.match(r"(?:typedef|static_assert|return|asm|concept)\b", head):
        return False
    normalized = _normalize_operator(head)
    if "(" in normalized:
        stripped = re.sub(r"\s*=\s*(?:delete|default|0)$", "", normalized)
        parsed = _function_parts(stripped)
        if parsed is None:
            return False
        prefix = parsed[0].strip()
        return not re.fullmatch(_QUALIFIED, prefix) or prefix == class_name
    return bool(
        _TYPE_WORDS.fullmatch(re.sub(r"\{\s*\}$", "", normalized)) and re.search(r"\w", normalized)
    )


def is_member_accessor(
    head: str,
    body: str,
    *,
    current_record: RecordMembers | None,
    resolve_record: Callable[[bool, tuple[str, ...]], RecordMembers | None] | None = None,
) -> bool:
    """Whether a definition is a class/struct/union member accessor returning a member path."""
    body_match = _ACCESSOR.fullmatch(body)
    cleaned = strip_cpp_declaration_prefixes(head.strip())
    if body_match is None or not cleaned:
        return False
    has_this = bool(body_match.group("this"))
    root = body_match.group("root")
    parsed = None if root in _NON_MEMBER_ROOTS else _function_parts(_normalize_operator(cleaned))
    if parsed is None:
        return False
    prefix_text = parsed[0].strip()
    if (
        _DISALLOWED_ACCESSOR_SPECIFIER.search(prefix_text)
        or re.fullmatch(_QUALIFIED, prefix_text)
        or (not has_this and root in _parameter_names(parsed[1]))
    ):
        return False
    record = _accessor_record(prefix_text, current_record, resolve_record)
    if record is None:
        return False
    if re.search(r"\bstatic\b", prefix_text):
        return not has_this and root in record.static_fields
    return has_this or root in record.fields


def _accessor_record(
    prefix_text: str,
    current_record: RecordMembers | None,
    resolve_record: Callable[[bool, tuple[str, ...]], RecordMembers | None] | None,
) -> RecordMembers | None:
    qualified = _declarator_qualifier(prefix_text)
    if current_record is not None:
        return None if qualified is not None else current_record
    if qualified is None or resolve_record is None:
        return None
    return resolve_record(*qualified)


def is_empty_destructor(head: str, body: str, class_name: str) -> bool:
    """Whether a definition is an empty destructor ``~Class() {}`` or ``Class::~Class() {}``."""
    if body.strip():
        return False
    cleaned = strip_cpp_declaration_prefixes(head.strip())
    match = _DESTRUCTOR_HEAD.fullmatch(cleaned)
    if match is None:
        return False
    name = match.group("name")
    qualifier = match.group("qualifier")
    if qualifier is None:
        return bool(class_name) and name == class_name
    owner = re.sub(r"<.*$", "", qualifier.split("::")[-1]).strip()
    return owner == name


def is_storing_constructor(head: str, body: str, class_name: str) -> bool:
    """An empty constructor may only store its own arguments, possibly moved."""
    if body.strip():
        return False
    # A class template's specialization qualifies the constructor name, not its arguments.
    signature = re.sub(
        rf"({_NAME})\s*<\s*{_NAME}(?:\s*,\s*{_NAME})*\s*>\s*::",
        r"\1::",
        strip_cpp_declaration_prefixes(head),
        count=1,
    )
    match = re.fullmatch(
        rf"(?:explicit\s+|constexpr\s+|inline\s+)*({_QUALIFIED})\s*\(([^()]*)\)"
        r"\s*(?:noexcept\s*)?(?::(.*))?",
        signature,
        re.DOTALL,
    )
    if not match:
        return False
    name, arguments, initializers = match.groups()
    parts = name.split("::")
    if parts[-1] != (parts[-2] if len(parts) > 1 else class_name):
        return False
    names = _constructor_parameter_names(arguments)
    if names is None:
        return False
    if initializers is None:
        return True
    items = _top_level_commas(initializers)
    return items is not None and all(_stores_parameter(item, names) for item in items)


def _stores_parameter(item: str, names: set[str]) -> bool:
    store = re.fullmatch(rf"\s*{_QUALIFIED}\s*([({{])\s*(.*?)\s*([)}}])\s*", item, re.DOTALL)
    if not store or (store[1], store[3]) not in {("(", ")"), ("{", "}")}:
        return False
    value = store[2]
    if not value:
        return True
    move = re.fullmatch(r"std::move\s*\(\s*(.*?)\s*\)", value, re.DOTALL)
    member = re.fullmatch(rf"({_NAME})(?:\s*\.\s*{_NAME})?", move[1] if move else value)
    return bool(member and member[1] in names)
