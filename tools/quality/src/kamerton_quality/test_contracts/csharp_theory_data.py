"""Strict allowlist verification for labeled xUnit v3 Theory data sources."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..csharp.audit import mask_csharp_non_code
from ..source_audit.source_audit_spans import matching_delimiter
from .csharp_theory_index import (
    CSharpDocument,
    CSharpTypeDeclaration,
    CSharpTypeIndex,
    MemberDeclaration,
    MemberDefinition,
    build_csharp_type_index,
    direct_type_members,
    load_csharp_documents,
    match_member_declaration,
    parse_method_body,
    strip_leading_attributes,
)
from .csharp_theory_rows import (
    decode_csharp_label,
    extract_labels_from_block,
    extract_labels_from_expression,
    extract_labels_from_row_items,
    extract_row_label,
    matching_generic_close,
    skip_spaces,
    split_top_level,
    split_top_level_statements,
    strip_enumerator_suffix,
    trim_slice,
)

_NON_DATA_THEORY_ATTRIBUTES = frozenset({"Theory", "Trait"})
_ALLOWED_CLASS_DATA_NAMED_ARGS = frozenset(
    {
        "DisableDiscoveryEnumeration",
        "Explicit",
        "Label",
        "Skip",
        "SkipType",
        "SkipUnless",
        "SkipWhen",
        "TestDisplayName",
        "Timeout",
    }
)
_ALLOWED_MEMBER_DATA_NAMED_ARGS = _ALLOWED_CLASS_DATA_NAMED_ARGS | {"MemberType"}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_NAME = re.compile(r"(?:global::)?[A-Za-z_][A-Za-z0-9_.]*\Z")
_NAMEOF = re.compile(r"nameof\s*\(\s*(?P<target>[A-Za-z_][A-Za-z0-9_.]*)\s*\)\Z")
_TYPEOF = re.compile(r"typeof\s*\(\s*(?P<target>(?:global::)?[A-Za-z_][A-Za-z0-9_.<>, \t]*)\s*\)\Z")
_NAMED_ASSIGNMENT = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)(?P<value>[\s\S]*)\Z")
_MEMBER_MODIFIERS = (
    r"(?:(?:public|private|protected|internal|static|readonly|new|sealed|override|"
    r"virtual|unsafe|extern|required|partial)\s+)*"
)
_EXPLICIT_ENUMERATOR_FORWARD = re.compile(
    r"^(?:(?:System\.Collections\.)?IEnumerator\s+)?(?:System\.Collections\.)?"
    r"IEnumerable\.GetEnumerator\s*\(\s*\)\s*"
    r"(?:=>\s*(?:this\.)?GetEnumerator\s*\(\s*\)\s*;|"
    r"\{\s*return\s+(?:this\.)?GetEnumerator\s*\(\s*\)\s*;\s*\})$"
)
_THEORY_DATA_BASE = re.compile(
    r"^(?:global::)?(?:Xunit\.)?TheoryData\s*<(?P<generics>[^;{}()]+)>(?P<rest>[\s\S]*)$"
)
_ROW_ENUMERABLE_BASE = re.compile(
    r"^(?:global::)?(?:System\.Collections\.Generic\.)?IEnumerable\s*<"
    r"\s*(?:global::)?(?:Xunit\.)?(?:ITheoryDataRow|TheoryDataRow(?:\s*<[^;{}()]+>)?)\s*>$"
)
_CONSTRUCTOR_HEADER = re.compile(
    r"^(?:(?:public|private|protected|internal)\s+)*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_ADD_CALL = re.compile(r"^(?:(?:this|base)\.)?Add\s*\(")
_EMPTY_BASE_CTOR = re.compile(r":\s*base\s*\(\s*\)\s*(?=\{)")
_GET_ENUMERATOR_MEMBER = re.compile(
    rf"^(?P<mods>{_MEMBER_MODIFIERS})"
    r"(?P<return_type>[A-Za-z_][A-Za-z0-9_.:<>,? \t\[\]]+?)\s+GetEnumerator(?=\s*\()"
)


@dataclass(frozen=True, slots=True)
class _ParsedAttribute:
    name: str
    generic_argument: str | None
    arguments_source: str | None
    arguments_masked: str | None


def _normalize_attribute_name(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if ":" in cleaned and not cleaned.startswith("global::"):
        cleaned = cleaned.split(":", 1)[1].strip()
    cleaned = cleaned.removeprefix("global::")
    if "." in cleaned:
        prefix, _, tail = cleaned.rpartition(".")
        if prefix == "Xunit":
            cleaned = tail
    if cleaned.endswith("Attribute") and cleaned != "Attribute":
        cleaned = cleaned.removesuffix("Attribute")
    return cleaned


def _parse_single_attribute(source: str, masked: str) -> _ParsedAttribute | None:
    src, msk = trim_slice(source, masked)
    if not msk:
        return None
    paren_index = msk.find("(")
    head_msk = msk if paren_index < 0 else msk[:paren_index]
    args_src: str | None = None
    args_msk: str | None = None
    if paren_index >= 0:
        closing = matching_delimiter(msk, paren_index, "(", ")")
        if closing is None or msk[closing + 1 :].strip():
            return None
        args_src = src[paren_index + 1 : closing]
        args_msk = msk[paren_index + 1 : closing]
    generic_arg: str | None = None
    angle_index = head_msk.find("<")
    if angle_index >= 0:
        angle_close = matching_generic_close(head_msk, angle_index)
        if angle_close is None or head_msk[angle_close + 1 :].strip():
            return None
        generic_arg = head_msk[angle_index + 1 : angle_close].strip()
        head_msk = head_msk[:angle_index]
    name = _normalize_attribute_name(head_msk)
    return _ParsedAttribute(name, generic_arg, args_src, args_msk) if name else None


def _parse_theory_attributes(attributes: str) -> tuple[_ParsedAttribute, ...] | None:
    masked = mask_csharp_non_code(attributes)
    parsed: list[_ParsedAttribute] = []
    offset = 0
    length = len(masked)
    while offset < length:
        offset = skip_spaces(masked, offset)
        if offset >= length:
            break
        if masked[offset] != "[":
            return None
        closing = matching_delimiter(masked, offset, "[", "]")
        if closing is None:
            return None
        for part_src, part_msk in split_top_level(
            attributes[offset + 1 : closing], masked[offset + 1 : closing]
        ):
            entry = _parse_single_attribute(part_src, part_msk)
            if entry is None:
                return None
            parsed.append(entry)
        offset = closing + 1
    return tuple(parsed)


def _extract_inline_data_label(attribute: _ParsedAttribute) -> str | None:
    if (
        attribute.generic_argument is not None
        or attribute.arguments_source is None
        or attribute.arguments_masked is None
    ):
        return None
    labels: list[str] = []
    for arg_src, arg_msk in split_top_level(attribute.arguments_source, attribute.arguments_masked):
        trimmed_src, trimmed_msk = trim_slice(arg_src, arg_msk)
        if not trimmed_src:
            return None
        assignment = _NAMED_ASSIGNMENT.fullmatch(trimmed_msk)
        if assignment is None or assignment.group("name") != "Label":
            continue
        decoded = decode_csharp_label(trimmed_src[assignment.start("value") :])
        if decoded is None:
            return None
        labels.append(decoded)
    return labels[0] if len(labels) == 1 else None


def _parse_typeof_argument(raw_masked: str) -> str | None:
    match = _TYPEOF.fullmatch(raw_masked.strip())
    if match is None:
        return None
    target = match.group("target").strip()
    return target if _TYPE_NAME.fullmatch(target) is not None else None


def _parse_member_data_target(attribute: _ParsedAttribute) -> tuple[str, str | None] | None:
    if (
        attribute.generic_argument is not None
        or attribute.arguments_source is None
        or attribute.arguments_masked is None
    ):
        return None
    arguments = split_top_level(attribute.arguments_source, attribute.arguments_masked)
    first_src, first_msk = trim_slice(*arguments[0])
    nameof_match = _NAMEOF.fullmatch(first_msk)
    if nameof_match is not None:
        member_name = nameof_match.group("target").rsplit(".", 1)[-1]
    else:
        decoded = decode_csharp_label(first_src)
        if decoded is None or _IDENTIFIER.fullmatch(decoded) is None:
            return None
        member_name = decoded
    return _parse_member_data_named_args(member_name, arguments[1:])


def _parse_member_data_named_args(
    member_name: str, named_args: Sequence[tuple[str, str]]
) -> tuple[str, str | None] | None:
    member_type: str | None = None
    for arg_src, arg_msk in named_args:
        _, trimmed_msk = trim_slice(arg_src, arg_msk)
        assignment = _NAMED_ASSIGNMENT.fullmatch(trimmed_msk)
        if assignment is None or assignment.group("name") not in _ALLOWED_MEMBER_DATA_NAMED_ARGS:
            return None
        if assignment.group("name") == "MemberType":
            if member_type is not None:
                return None
            member_type = _parse_typeof_argument(trimmed_msk[assignment.start("value") :])
            if member_type is None:
                return None
    return (member_name, member_type)


def _all_named_class_data_args(arguments: Sequence[tuple[str, str]]) -> bool:
    for arg_src, arg_msk in arguments:
        _, trimmed_msk = trim_slice(arg_src, arg_msk)
        assignment = _NAMED_ASSIGNMENT.fullmatch(trimmed_msk)
        if assignment is None or assignment.group("name") not in _ALLOWED_CLASS_DATA_NAMED_ARGS:
            return False
    return True


def _parse_class_data_target(attribute: _ParsedAttribute) -> str | None:
    if attribute.generic_argument is not None:
        generic_target = attribute.generic_argument.strip()
        if _TYPE_NAME.fullmatch(generic_target) is None:
            return None
        if attribute.arguments_masked is not None and attribute.arguments_masked.strip():
            args = split_top_level(attribute.arguments_source or "", attribute.arguments_masked)
            if not _all_named_class_data_args(args):
                return None
        return generic_target
    if attribute.arguments_source is None or attribute.arguments_masked is None:
        return None
    arguments = split_top_level(attribute.arguments_source, attribute.arguments_masked)
    _, first_msk = trim_slice(*arguments[0])
    parsed_target = _parse_typeof_argument(first_msk)
    if parsed_target is None or not _all_named_class_data_args(arguments[1:]):
        return None
    return parsed_target


def _extract_member_data_labels(
    types: Sequence[CSharpTypeDeclaration], member_name: str
) -> tuple[str, ...] | None:
    matched: list[MemberDefinition | None] = []
    for type_decl in types:
        for member in direct_type_members(type_decl):
            is_named, definition = match_member_declaration(member, member_name)
            if is_named:
                matched.append(definition)
    if len(matched) != 1 or matched[0] is None:
        return None
    definition = matched[0]
    if definition.is_block:
        return extract_labels_from_block(
            definition.body_source, definition.body_masked, definition.return_type
        )
    return extract_labels_from_expression(
        definition.body_source, definition.body_masked, definition.return_type
    )


def _has_parameterless_primary_ctor(header_before_colon: str) -> bool:
    paren = header_before_colon.find("(")
    if paren < 0:
        return True
    closing = matching_delimiter(header_before_colon, paren, "(", ")")
    return closing is not None and not header_before_colon[paren + 1 : closing].strip()


def _extract_single_ctor_body(
    declaration: CSharpTypeDeclaration, members: Sequence[MemberDeclaration]
) -> tuple[str, str] | None:
    ctors: list[tuple[str, str]] = []
    for member in members:
        src, msk = strip_leading_attributes(member.source, member.masked)
        ctor_match = _CONSTRUCTOR_HEADER.match(msk)
        if ctor_match is None or ctor_match.group("name") != declaration.name:
            continue
        close_p = matching_delimiter(msk, ctor_match.end() - 1, "(", ")")
        if close_p is None or msk[ctor_match.end() : close_p].strip():
            return None
        after_src, after_msk = trim_slice(src[close_p + 1 :], msk[close_p + 1 :])
        if after_msk.startswith(":"):
            if _EMPTY_BASE_CTOR.match(after_msk) is None:
                return None
            brace = after_msk.index("{")
            after_src, after_msk = after_src[brace:], after_msk[brace:]
        if (
            not after_msk.startswith("{")
            or matching_delimiter(after_msk, 0, "{", "}") != len(after_msk) - 1
        ):
            return None
        ctors.append((after_src[1:-1], after_msk[1:-1]))
    return ctors[0] if len(ctors) == 1 else None


def _extract_constructor_add_labels(
    declaration: CSharpTypeDeclaration, members: Sequence[MemberDeclaration]
) -> tuple[str, ...] | None:
    ctor_body = _extract_single_ctor_body(declaration, members)
    if ctor_body is None:
        return None
    statements = split_top_level_statements(*ctor_body)
    if not statements:
        return None
    labels: list[str] = []
    for stmt_src, stmt_msk in statements:
        add_match = _ADD_CALL.match(stmt_msk)
        if add_match is None:
            return None
        close_p = matching_delimiter(stmt_msk, add_match.end() - 1, "(", ")")
        if close_p is None or stmt_msk[close_p + 1 :].strip():
            return None
        label = extract_row_label(
            stmt_src[add_match.end() : close_p],
            stmt_msk[add_match.end() : close_p],
            allow_target_typed_new=False,
        )
        if label is None:
            return None
        labels.append(label)
    return tuple(labels)


def _extract_theory_data_subclass_labels(
    declaration: CSharpTypeDeclaration, base_src: str, base_msk: str
) -> tuple[str, ...] | None:
    members = direct_type_members(declaration)
    if any(re.search(r"\bGetEnumerator\s*\(", member.masked) for member in members):
        return None
    match = _THEORY_DATA_BASE.fullmatch(base_msk)
    if match is None:
        return None
    rest_start = match.start("rest")
    rest_src, rest_msk = trim_slice(base_src[rest_start:], base_msk[rest_start:])
    if rest_msk:
        if (
            not rest_msk.startswith("(")
            or matching_delimiter(rest_msk, 0, "(", ")") != len(rest_msk) - 1
        ):
            return None
        if any(
            (
                ctor_match := _CONSTRUCTOR_HEADER.match(
                    strip_leading_attributes(member.source, member.masked)[1]
                )
            )
            and ctor_match.group("name") == declaration.name
            for member in members
        ):
            return None
        return extract_labels_from_row_items(
            rest_src[1:-1], rest_msk[1:-1], allow_target_typed_new=False
        )
    return _extract_constructor_add_labels(declaration, members)


def _extract_enumerable_class_data_labels(
    declaration: CSharpTypeDeclaration,
) -> tuple[str, ...] | None:
    typed_enumerators: list[MemberDefinition | None] = []
    for member in direct_type_members(declaration):
        src, msk = strip_leading_attributes(member.source, member.masked)
        if re.search(r"\bIEnumerable\.GetEnumerator\s*\(", msk):
            if _EXPLICIT_ENUMERATOR_FORWARD.fullmatch(msk) is None:
                return None
            continue
        match = _GET_ENUMERATOR_MEMBER.match(msk)
        if match is None:
            continue
        if "static" in match.group("mods").split():
            return None
        typed_enumerators.append(
            parse_method_body(
                match.group("return_type").strip(), src[match.end() :], msk[match.end() :]
            )
        )
    if len(typed_enumerators) != 1 or typed_enumerators[0] is None:
        return None
    enumerator = typed_enumerators[0]
    if enumerator.is_block:
        return extract_labels_from_block(
            enumerator.body_source,
            enumerator.body_masked,
            enumerator.return_type,
            returns_enumerator=True,
        )
    stripped = strip_enumerator_suffix(
        enumerator.body_source, enumerator.body_masked, returns_enumerator=True
    )
    if stripped is None:
        return None
    return extract_labels_from_expression(
        stripped[0], stripped[1], enumerator.return_type.replace("IEnumerator<", "IEnumerable<")
    )


def _extract_class_data_labels(types: Sequence[CSharpTypeDeclaration]) -> tuple[str, ...] | None:
    if len(types) != 1:
        return None
    declaration = types[0]
    colon = declaration.header_masked.find(":")
    if colon < 0 or not _has_parameterless_primary_ctor(declaration.header_masked[:colon]):
        return None
    bases = split_top_level(
        declaration.header_source[colon + 1 :], declaration.header_masked[colon + 1 :]
    )
    for base_src, base_msk in bases:
        trimmed_src, trimmed_msk = trim_slice(base_src, base_msk)
        if _THEORY_DATA_BASE.fullmatch(trimmed_msk) is not None:
            return _extract_theory_data_subclass_labels(declaration, trimmed_src, trimmed_msk)
    for _, base_msk in bases:
        if _ROW_ENUMERABLE_BASE.fullmatch(base_msk.strip()) is not None:
            return _extract_enumerable_class_data_labels(declaration)
    return None


def _resolve_member_data_attribute(
    attribute: _ParsedAttribute,
    origin: CSharpTypeDeclaration | None,
    type_index: CSharpTypeIndex,
) -> tuple[str, ...] | None:
    parsed = _parse_member_data_target(attribute)
    if parsed is None:
        return None
    member_name, member_type_name = parsed
    targets = (
        type_index.declarations_of(origin)
        if member_type_name is None and origin is not None
        else type_index.resolve_type(member_type_name, origin)
        if member_type_name is not None
        else ()
    )
    return _extract_member_data_labels(targets, member_name) if targets else None


def _labels_for_attribute(
    attribute: _ParsedAttribute,
    origin: CSharpTypeDeclaration | None,
    type_index: CSharpTypeIndex,
) -> tuple[str, ...] | None:
    if attribute.name in _NON_DATA_THEORY_ATTRIBUTES:
        return ()
    if attribute.name == "InlineData":
        label = _extract_inline_data_label(attribute)
        return (label,) if label is not None else None
    if attribute.name == "MemberData":
        return _resolve_member_data_attribute(attribute, origin, type_index)
    if attribute.name == "ClassData":
        class_name = _parse_class_data_target(attribute)
        if class_name is None:
            return None
        return _extract_class_data_labels(type_index.resolve_type(class_name, origin))
    return None


def csharp_theory_parameter_ids_are_declared(
    attributes: str,
    origin: CSharpTypeDeclaration | None,
    type_index: CSharpTypeIndex,
) -> bool:
    """Return True iff every row of every theory data source has a unique literal case label."""
    parsed = _parse_theory_attributes(attributes)
    if parsed is None:
        return False
    labels: list[str] = []
    for attribute in parsed:
        attribute_labels = _labels_for_attribute(attribute, origin, type_index)
        if attribute_labels is None:
            return False
        labels.extend(attribute_labels)
    return bool(labels) and len(labels) == len(set(labels))


__all__ = [
    "CSharpDocument",
    "CSharpTypeDeclaration",
    "CSharpTypeIndex",
    "build_csharp_type_index",
    "csharp_theory_parameter_ids_are_declared",
    "load_csharp_documents",
]
