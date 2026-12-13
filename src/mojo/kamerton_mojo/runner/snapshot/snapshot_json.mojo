"""Owned closed-shape JSON primitives for current phase snapshot joins, not compatibility readers."""

from std.collections import List
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.types import RunnerJsonTokenKind, RunnerJsonValue


def field(
    value: RunnerJsonValue, expected: String
) raises OperationFailure -> RunnerJsonValue:
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            var child = cursor.take_json_value()
            if name == expected:
                return child^
    except _:
        raise _io("invalid_snapshot_json_object")
    raise _io("missing_snapshot_json_field:" + expected)


def closed(value: RunnerJsonValue, names: List[String]) raises OperationFailure:
    var count = 0
    var complete: Bool
    var unknown = False
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var member = cursor.take_member_name()
            var found = False
            for name in names:
                found = found or member == name
            unknown = unknown or not found
            _ = cursor.take_json_value()
            count += 1
        cursor.take_kind(RunnerJsonTokenKind.object_end)
        complete = cursor.at_end()
    except _:
        raise _io("invalid_closed_snapshot_json_object")
    if unknown or not complete or count != len(names):
        raise _io("incomplete_or_unknown_snapshot_json_object")


def text(value: RunnerJsonValue) raises OperationFailure -> String:
    var result: String
    var complete: Bool
    try:
        var cursor = _TokenCursor(value.tokens())
        result = cursor.take_string()
        complete = cursor.at_end()
    except _:
        raise _io("invalid_snapshot_json_string")
    if not complete:
        raise _io("invalid_snapshot_json_string")
    return result


def digest(value: RunnerJsonValue) raises OperationFailure -> String:
    var result = text(value)
    if not _is_lowercase_sha256(result):
        raise _io("invalid_snapshot_json_digest")
    return result


def canonical(value: RunnerJsonValue) raises OperationFailure -> List[UInt8]:
    try:
        return _canonicalize_json_value(value)
    except _:
        raise _io("invalid_snapshot_json_value")


def equal(
    actual: RunnerJsonValue, expected: RunnerJsonValue, role: String
) raises OperationFailure:
    if canonical(actual) != canonical(expected):
        raise _usage("snapshot_identity_mismatch:" + role)


def array(
    value: RunnerJsonValue,
) raises OperationFailure -> List[RunnerJsonValue]:
    var children = List[RunnerJsonValue]()
    var complete: Bool
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.array_start)
        while cursor.current_kind() != RunnerJsonTokenKind.array_end:
            children.append(cursor.take_json_value())
        cursor.take_kind(RunnerJsonTokenKind.array_end)
        complete = cursor.at_end()
    except _:
        raise _io("invalid_snapshot_json_array")
    if not complete:
        raise _io("invalid_snapshot_json_array")
    return children^


def single(value: RunnerJsonValue) raises OperationFailure -> RunnerJsonValue:
    var children = array(value)
    if len(children) != 1:
        raise _usage("exactly_one_snapshot_required")
    return children[0].copy()


def parse_unsigned_json_string(
    value: RunnerJsonValue, refusal_identifier: String
) raises OperationFailure -> UInt64:
    var spelling = text(value)
    if spelling == "0":
        return 0
    try:
        return _positive_byte_count(spelling)
    except _:
        raise _io(refusal_identifier)
