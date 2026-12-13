"""RFC 8785 emission for parsed runner-owned JSON token tapes."""

from std.collections import List

from kamerton_mojo.configuration.canonical_json import (
    _insertion_sort,
    _ordered_after,
    _utf16_units,
)
from kamerton_mojo.configuration.serialization import (
    _format_configuration_number,
)
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.types import (
    RunnerJsonToken,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)


@fieldwise_init
struct _CanonicalMember(ImplicitlyCopyable):
    var name: String
    var value_start: Int
    var value_end: Int


def _append_ascii(mut output: List[UInt8], value: String):
    output.extend(value.as_bytes())


def _append_json_string_array(mut output: List[UInt8], values: List[String]):
    _append_ascii(output, "[")
    for index in range(len(values)):
        if index != 0:
            _append_ascii(output, ",")
        _append_json_string(output, values[index])
    _append_ascii(output, "]")


def _lower_hex(value: UInt8) -> UInt8:
    if value < 10:
        return UInt8(ord("0")) + value
    return UInt8(ord("a")) + value - 10


def _append_control_escape(mut output: List[UInt8], value: UInt8):
    _append_ascii(output, "\\u00")
    output.append(_lower_hex(value >> UInt8(4)))
    output.append(_lower_hex(value & 0x0F))


def _append_json_string(mut output: List[UInt8], value: String):
    """Append the canonical JSON spelling of one validated Unicode string."""
    output.append(UInt8(ord('"')))
    for byte in value.as_bytes():
        if byte == UInt8(ord('"')):
            _append_ascii(output, '\\"')
        elif byte == UInt8(ord("\\")):
            _append_ascii(output, "\\\\")
        elif byte == 0x08:
            _append_ascii(output, "\\b")
        elif byte == 0x09:
            _append_ascii(output, "\\t")
        elif byte == 0x0A:
            _append_ascii(output, "\\n")
        elif byte == 0x0C:
            _append_ascii(output, "\\f")
        elif byte == 0x0D:
            _append_ascii(output, "\\r")
        elif byte < 0x20:
            _append_control_escape(output, byte)
        else:
            output.append(byte)
    output.append(UInt8(ord('"')))


def _scan_value_end(
    tokens: List[RunnerJsonToken], start: Int
) raises RunnerRequestError -> Int:
    if start < 0 or start >= len(tokens):
        raise RunnerRequestError.schema
    var kind = tokens[start].kind()
    if (
        kind == RunnerJsonTokenKind.string
        or kind == RunnerJsonTokenKind.number
        or kind == RunnerJsonTokenKind.boolean_true
        or kind == RunnerJsonTokenKind.boolean_false
        or kind == RunnerJsonTokenKind.null
    ):
        return start + 1
    if kind == RunnerJsonTokenKind.array_start:
        var offset = start + 1
        while (
            offset < len(tokens)
            and tokens[offset].kind() != RunnerJsonTokenKind.array_end
        ):
            offset = _scan_value_end(tokens, offset)
        if offset >= len(tokens):
            raise RunnerRequestError.schema
        return offset + 1
    if kind == RunnerJsonTokenKind.object_start:
        var offset = start + 1
        while (
            offset < len(tokens)
            and tokens[offset].kind() != RunnerJsonTokenKind.object_end
        ):
            if tokens[offset].kind() != RunnerJsonTokenKind.member_name:
                raise RunnerRequestError.schema
            offset = _scan_value_end(tokens, offset + 1)
        if offset >= len(tokens):
            raise RunnerRequestError.schema
        return offset + 1
    raise RunnerRequestError.schema


def _name_precedes(left: String, right: String) -> Bool:
    """Compare member names by RFC 8785 UTF-16 code-unit order."""
    var left_units = _utf16_units(left)
    var right_units = _utf16_units(right)
    return _ordered_after(left_units, right_units)


def _member_precedes(left: _CanonicalMember, right: _CanonicalMember) -> Bool:
    return _name_precedes(left.name, right.name)


def _sort_members(mut members: List[_CanonicalMember]):
    _insertion_sort[_CanonicalMember, _member_precedes](members)


def _object_members(
    tokens: List[RunnerJsonToken], start: Int
) raises RunnerRequestError -> Tuple[List[_CanonicalMember], Int]:
    var members = List[_CanonicalMember]()
    var offset = start + 1
    while (
        offset < len(tokens)
        and tokens[offset].kind() != RunnerJsonTokenKind.object_end
    ):
        if tokens[offset].kind() != RunnerJsonTokenKind.member_name:
            raise RunnerRequestError.schema
        var name = tokens[offset].text()
        var value_start = offset + 1
        var value_end = _scan_value_end(tokens, value_start)
        members.append(
            _CanonicalMember(
                name=name,
                value_start=value_start,
                value_end=value_end,
            )
        )
        offset = value_end
    if offset >= len(tokens):
        raise RunnerRequestError.schema
    _sort_members(members)
    return (members^, offset + 1)


def _canonical_number(lexeme: String) raises RunnerRequestError -> String:
    # Runner JSON number-valued evidence is binary64, including exact widening of stored FP32 loss.
    # An integral ECMAScript spelling does not turn it into a typed configuration/count integer.
    # Those fields retain their own existing admission; this emitter owns only RFC8785 spelling.
    var parsed: Float64
    try:
        parsed = Float64(lexeme)
    except _:
        raise RunnerRequestError.schema
    try:
        return _format_configuration_number(parsed)
    except _:
        raise RunnerRequestError.schema


def _emit_array(
    tokens: List[RunnerJsonToken],
    start: Int,
    mut output: List[UInt8],
) raises RunnerRequestError -> Int:
    output.append(UInt8(ord("[")))
    var offset = start + 1
    var first = True
    while (
        offset < len(tokens)
        and tokens[offset].kind() != RunnerJsonTokenKind.array_end
    ):
        if not first:
            output.append(UInt8(ord(",")))
        first = False
        offset = _emit_value(tokens, offset, output)
    if offset >= len(tokens):
        raise RunnerRequestError.schema
    output.append(UInt8(ord("]")))
    return offset + 1


def _emit_object(
    tokens: List[RunnerJsonToken],
    start: Int,
    mut output: List[UInt8],
) raises RunnerRequestError -> Int:
    var member_data = _object_members(tokens, start)
    var members = member_data[0].copy()
    output.append(UInt8(ord("{")))
    for index in range(len(members)):
        if index != 0:
            output.append(UInt8(ord(",")))
        _append_json_string(output, members[index].name)
        output.append(UInt8(ord(":")))
        var observed_end = _emit_value(
            tokens, members[index].value_start, output
        )
        if observed_end != members[index].value_end:
            raise RunnerRequestError.schema
    output.append(UInt8(ord("}")))
    return member_data[1]


def _emit_value(
    tokens: List[RunnerJsonToken],
    start: Int,
    mut output: List[UInt8],
) raises RunnerRequestError -> Int:
    if start < 0 or start >= len(tokens):
        raise RunnerRequestError.schema
    var token = tokens[start]
    var kind = token.kind()
    if kind == RunnerJsonTokenKind.string:
        _append_json_string(output, token.text())
        return start + 1
    if kind == RunnerJsonTokenKind.number:
        _append_ascii(output, _canonical_number(token.text()))
        return start + 1
    if kind == RunnerJsonTokenKind.boolean_true:
        _append_ascii(output, "true")
        return start + 1
    if kind == RunnerJsonTokenKind.boolean_false:
        _append_ascii(output, "false")
        return start + 1
    if kind == RunnerJsonTokenKind.null:
        _append_ascii(output, "null")
        return start + 1
    if kind == RunnerJsonTokenKind.array_start:
        return _emit_array(tokens, start, output)
    if kind == RunnerJsonTokenKind.object_start:
        return _emit_object(tokens, start, output)
    raise RunnerRequestError.schema


def _canonicalize_json_value(
    value: RunnerJsonValue,
) raises RunnerRequestError -> List[UInt8]:
    """Return fresh canonical bytes for one complete parsed JSON value."""
    var tokens = value.tokens()
    var output = List[UInt8]()
    var end = _emit_value(tokens, 0, output)
    if end != len(tokens):
        raise RunnerRequestError.schema
    return output^
