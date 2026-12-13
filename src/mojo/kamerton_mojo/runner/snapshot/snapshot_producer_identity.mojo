"""Closed mojo producer identity shape; catalog/source/build truth is caller-owned."""

from std.collections import List

from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.report.report_parsing import _is_nonblank
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.types import (
    RunnerJsonToken,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack.records import _name_less


struct MojoSnapshotProducerIdentity(Movable):
    """Structurally admitted facts; retained build evidence still has to prove every claim."""

    var _bytes: List[UInt8]

    def __init__(out self, var bytes: List[UInt8]):
        self._bytes = bytes^

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()


def _member(
    mut cursor: _TokenCursor, expected: String
) raises RunnerRequestError:
    if cursor.take_member_name() != expected:
        raise RunnerRequestError.schema


def _git_identity(value: String) -> Bool:
    var bytes = value.as_bytes()
    if len(bytes) != 40 and len(bytes) != 64:
        return False
    var nonzero = False
    for byte in bytes:
        if not (byte >= 48 and byte <= 57 or byte >= 97 and byte <= 102):
            return False
        nonzero = nonzero or byte != 48
    return nonzero


def _relative_path(value: String) -> Bool:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or bytes[0] == 47:
        return False
    var segment = 0
    for index in range(len(bytes) + 1):
        if index < len(bytes) and (bytes[index] == 0 or bytes[index] == 92):
            return False
        if index == len(bytes) or bytes[index] == 47:
            var width = index - segment
            if (
                width == 0
                or width == 1
                and bytes[segment] == 46
                or width == 2
                and bytes[segment] == 46
                and bytes[segment + 1] == 46
            ):
                return False
            segment = index + 1
    return True


def _implementation(mut cursor: _TokenCursor) raises RunnerRequestError:
    # Shape only: the actual native factory derives registration from compiled
    # catalog bytes. Accepting a shape never supplies registration authority.
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    _member(cursor, "engine_id")
    var engine = Optional[String]()
    if cursor.current_kind() == RunnerJsonTokenKind.null:
        cursor.take_kind(RunnerJsonTokenKind.null)
    else:
        engine = Optional(cursor.take_string())
    _member(cursor, "family_id")
    if cursor.take_string() != "mojo":
        raise RunnerRequestError.schema
    _member(cursor, "projection_id")
    if cursor.take_string() != "mojo":
        raise RunnerRequestError.schema
    _member(cursor, "registered")
    var registered = cursor.take_boolean()
    if (registered and (not engine or engine.value() != "mojo")) or (
        not registered and engine
    ):
        raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)


def _source(mut cursor: _TokenCursor) raises RunnerRequestError:
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    _member(cursor, "commit")
    if cursor.current_kind() == RunnerJsonTokenKind.null:
        cursor.take_kind(RunnerJsonTokenKind.null)
    elif not _git_identity(cursor.take_string()):
        raise RunnerRequestError.schema
    _member(cursor, "roots")
    cursor.take_kind(RunnerJsonTokenKind.array_start)
    var previous = String("")
    var count = 0
    while cursor.current_kind() != RunnerJsonTokenKind.array_end:
        var root = cursor.take_string()
        if (
            not _relative_path(root)
            or count != 0
            and not _name_less(previous, root)
        ):
            raise RunnerRequestError.schema
        previous = root
        count += 1
    cursor.take_kind(RunnerJsonTokenKind.array_end)
    if count == 0:
        raise RunnerRequestError.schema
    _member(cursor, "tree")
    if not _git_identity(cursor.take_string()):
        raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)


def _toolchain(mut cursor: _TokenCursor) raises RunnerRequestError:
    cursor.take_kind(RunnerJsonTokenKind.array_start)
    var previous = String("")
    var count = 0
    while cursor.current_kind() != RunnerJsonTokenKind.array_end:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        _member(cursor, "name")
        var name = cursor.take_string()
        if (
            not _is_nonblank(name)
            or count != 0
            and not _name_less(previous, name)
        ):
            raise RunnerRequestError.schema
        _member(cursor, "version")
        if not _is_nonblank(cursor.take_string()):
            raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
        previous = name
        count += 1
    cursor.take_kind(RunnerJsonTokenKind.array_end)
    if count == 0:
        raise RunnerRequestError.schema


def _files(mut cursor: _TokenCursor, required: Bool) raises RunnerRequestError:
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    _member(cursor, "absence_reason")
    var absent = cursor.current_kind() != RunnerJsonTokenKind.null
    if absent:
        if not _is_nonblank(cursor.take_string()):
            raise RunnerRequestError.schema
    else:
        cursor.take_kind(RunnerJsonTokenKind.null)
    _member(cursor, "files")
    cursor.take_kind(RunnerJsonTokenKind.array_start)
    var previous = String("")
    var count = 0
    while cursor.current_kind() != RunnerJsonTokenKind.array_end:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        _member(cursor, "path")
        var path = cursor.take_string()
        if (
            not _relative_path(path)
            or count != 0
            and not _name_less(previous, path)
        ):
            raise RunnerRequestError.schema
        _member(cursor, "sha256")
        if not _is_lowercase_sha256(cursor.take_string()):
            raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
        previous = path
        count += 1
    cursor.take_kind(RunnerJsonTokenKind.array_end)
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    if (count == 0) != absent or required and count == 0:
        raise RunnerRequestError.schema


def admit_mojo_snapshot_producer(
    value: RunnerJsonValue,
) raises OperationFailure -> MojoSnapshotProducerIdentity:
    """Validate the current inline object; never query HEAD or substitute source hashes for binaries.

    This compiled native route requires actual application build artifacts. Admission here is only
    structural: the build/run orchestration and retained independent gates prove source linkage,
    consumed-root completeness and factual toolchain/lock/binary values before publication.
    """
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(value)
    except _:
        raise _io("invalid_mojo_producer_json")
    var tokens: List[RunnerJsonToken]
    try:
        var parser = _JsonParser(bytes)
        tokens = parser.parse()
    except _:
        raise _io("invalid_mojo_producer_json")
    var cursor = _TokenCursor(tokens^)
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        _member(cursor, "build_artifacts")
        _files(cursor, True)
        _member(cursor, "dependency_locks")
        _files(cursor, False)
        _member(cursor, "implementation")
        _implementation(cursor)
        _member(cursor, "source")
        _source(cursor)
        _member(cursor, "toolchain")
        _toolchain(cursor)
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise _io("invalid_mojo_producer_identity")
    if not cursor.at_end():
        raise _io("invalid_mojo_producer_identity")
    return MojoSnapshotProducerIdentity(bytes^)


def validate_snapshot_producer_shape(
    value: RunnerJsonValue,
) raises OperationFailure:
    """Distinguish malformed producer facts from a lawful but incompatible foreign cache owner."""
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(value)
    except _:
        raise _io("invalid_snapshot_producer_json")
    var tokens: List[RunnerJsonToken]
    try:
        var parser = _JsonParser(bytes)
        tokens = parser.parse()
    except _:
        raise _io("invalid_snapshot_producer_json")
    var cursor = _TokenCursor(tokens^)
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        _member(cursor, "build_artifacts")
        _files(cursor, False)
        _member(cursor, "dependency_locks")
        _files(cursor, False)
        _member(cursor, "implementation")
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        _member(cursor, "engine_id")
        var named = cursor.current_kind() != RunnerJsonTokenKind.null
        if named:
            if not _is_nonblank(cursor.take_string()):
                raise RunnerRequestError.schema
        else:
            cursor.take_kind(RunnerJsonTokenKind.null)
        for name in ["family_id", "projection_id"]:
            _member(cursor, name)
            if not _is_nonblank(cursor.take_string()):
                raise RunnerRequestError.schema
        _member(cursor, "registered")
        if cursor.take_boolean() != named:
            raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
        _member(cursor, "source")
        _source(cursor)
        _member(cursor, "toolchain")
        _toolchain(cursor)
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise _io("invalid_snapshot_producer_shape")
    if not cursor.at_end():
        raise _io("invalid_snapshot_producer_shape")
