"""Private v2 mapped-immutable proof; backing-file SHA is not full residency.

All PF_X load bytes must be authenticated. Originally writable LOAD data,
including relocated RELRO, is explicitly excluded; names never waive code.
Device IDs are observations from distinct kernel/stat namespaces, not equality
claims. Production recapture binds these documents; fixtures cannot qualify a
public capability. There is no old-version alias or compatibility reader.
"""

from std.ffi import external_call
from std.memory import Pointer
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue


comptime _MAPPED_LINK_QUERY_ID = (
    "max_current_image_mapped_immutable_and_backing_files_v1"
)

# contract: private C word selectors in max_gpu_link_transport.h; changing a
# value requires both transport owners to change, not a public schema alias.
comptime _AUTH_LOAD_COUNT = UInt32(4)
comptime _AUTH_FILESYSTEM = UInt32(5)
comptime _AUTH_FILE_MAJOR = UInt32(6)
comptime _AUTH_FILE_MINOR = UInt32(7)
comptime _AUTH_MAPPED_MAJOR = UInt32(8)
comptime _AUTH_MAPPED_MINOR = UInt32(9)
comptime _AUTH_EXECUTABLE_COUNT = UInt32(10)
comptime _AUTH_SEGMENT_BASE = UInt32(32)
comptime _AUTH_SEGMENT_STRIDE = UInt32(3)


def _auth_word(
    handle: Pointer[UInt8, MutAnyOrigin], selector: UInt32, index: UInt32
) raises OperationFailure -> UInt64:
    var value = external_call["kamerton_mojo_max_link_word", Int64](
        selector, handle, index
    )
    if value < 0:
        raise _io("max_link_authentication_transport_word_unavailable")
    return UInt64(value)


def _append_auth_device(
    mut bytes: List[UInt8],
    handle: Pointer[UInt8, MutAnyOrigin],
    index: UInt32,
    first_selector: UInt32,
) raises OperationFailure:
    _append_ascii(bytes, "[")
    for part in range(2):
        if part != 0:
            _append_ascii(bytes, ",")
        _append_json_string(
            bytes,
            String(_auth_word(handle, first_selector + UInt32(part), index)),
        )
    _append_ascii(bytes, "]")


def _append_auth_segment(
    mut bytes: List[UInt8],
    handle: Pointer[UInt8, MutAnyOrigin],
    index: UInt32,
    segment: UInt32,
) raises OperationFailure:
    # contract: private C selector layout:32 + three words per PT_LOAD; changes
    # require both transport readers to change, never a public scheme/ISA claim.
    var first = _AUTH_SEGMENT_BASE + segment * _AUTH_SEGMENT_STRIDE
    var flags = _auth_word(handle, first + 2, index)
    _append_ascii(bytes, '{"byte_count":')
    _append_json_string(bytes, String(_auth_word(handle, first + 1, index)))
    _append_ascii(bytes, ',"classification":')
    _append_json_string(
        bytes,
        "originally_writable_data" if flags & 2
        != 0 else "immutable_file_bytes",
    )
    _append_ascii(bytes, ',"elf_flags":')
    _append_json_string(bytes, String(flags))
    _append_ascii(bytes, ',"file_offset":')
    _append_json_string(bytes, String(_auth_word(handle, first, index)))
    _append_ascii(bytes, "}")


def _require_authentication_transport_census(
    count: UInt64,
) raises OperationFailure:
    # contract: same bounded private LOAD census as native max_link_segments;
    # increasing this admission bound changes resource scope, not hardware facts.
    if count == 0 or count > 64:
        raise _io("max_link_authentication_segment_census_invalid")


def capture_mapped_file_authentication(
    handle: Pointer[UInt8, MutAnyOrigin],
    index: UInt32,
    path: String,
    sha: String,
) raises OperationFailure -> List[UInt8]:
    var bytes = List[UInt8]()
    var count = _auth_word(handle, _AUTH_LOAD_COUNT, index)
    _require_authentication_transport_census(count)
    _append_ascii(bytes, '{"backing_sha256":')
    _append_json_string(bytes, sha)
    _append_ascii(bytes, ',"executable_segment_count":')
    _append_json_string(
        bytes, String(_auth_word(handle, _AUTH_EXECUTABLE_COUNT, index))
    )
    _append_ascii(bytes, ',"file_device":')
    _append_auth_device(bytes, handle, index, _AUTH_FILE_MAJOR)
    _append_ascii(bytes, ',"filesystem_type":')
    _append_json_string(
        bytes, String(_auth_word(handle, _AUTH_FILESYSTEM, index))
    )
    _append_ascii(bytes, ',"load_segment_count":')
    _append_json_string(bytes, String(count))
    _append_ascii(bytes, ',"load_segments":[')
    for segment in range(Int(count)):
        if segment != 0:
            _append_ascii(bytes, ",")
        _append_auth_segment(bytes, handle, index, UInt32(segment))
    _append_ascii(bytes, '],"mapped_device":')
    _append_auth_device(bytes, handle, index, _AUTH_MAPPED_MAJOR)
    _append_ascii(bytes, ',"path":')
    _append_json_string(bytes, path)
    _append_ascii(bytes, ',"snapshot_guard":')
    _append_json_string(bytes, "inode_extent_mtime_ctime_before_after")
    _append_ascii(bytes, "}")
    return bytes^


def _auth_decimal(
    spelling: String, key: String
) raises OperationFailure -> UInt64:
    if spelling == "0":
        return 0
    try:
        return _positive_byte_count(spelling)
    except _:
        raise _io("max_link_authentication_unsigned_column_invalid:" + key)


def _auth_uint(
    value: RunnerJsonValue, key: String
) raises OperationFailure -> UInt64:
    return _auth_decimal(text(field(value, key)), key)


def _require_auth_device(value: RunnerJsonValue) raises OperationFailure:
    var parts = array(value)
    if len(parts) != 2:
        raise _io("max_link_authentication_device_column_invalid")
    for index in range(len(parts)):
        ref part = parts[index]
        var number = _auth_decimal(text(part), "device")
        if number > UInt64(UInt32.MAX) or String(number) != text(part):
            raise _io("max_link_authentication_device_column_invalid")


def _require_auth_segment(
    row: RunnerJsonValue,
    backing_size: UInt64,
) raises OperationFailure -> Bool:
    closed(row, ["byte_count", "classification", "elf_flags", "file_offset"])
    var flags = _auth_uint(row, "elf_flags")
    var offset = _auth_uint(row, "file_offset")
    var size = _auth_uint(row, "byte_count")
    # contract: ELF PF_X=1/PF_W=2/PF_R=4. These are format flags, not tuning;
    # changing them changes the admitted binary-format interpretation.
    if flags > 7 or flags & 4 == 0 or flags & 3 == 3:
        raise _io("max_link_authentication_load_flags_invalid")
    if offset > backing_size or size > backing_size - offset:
        raise _io("max_link_authentication_load_extent_invalid")
    var expected = (
        "originally_writable_data" if flags & 2 != 0 else "immutable_file_bytes"
    )
    if text(field(row, "classification")) != expected:
        raise _io("max_link_authentication_classification_invalid")
    if flags & 2 == 0 and size == 0:
        raise _io("max_link_authentication_empty_immutable_load")
    return flags & 1 != 0


def _require_auth_segments(
    record: RunnerJsonValue,
    backing_size: UInt64,
) raises OperationFailure:
    var segments = array(field(record, "load_segments"))
    var expected = _auth_uint(record, "load_segment_count")
    if expected == 0 or expected > 64 or expected != UInt64(len(segments)):
        raise _io("max_link_authentication_load_denominator_mismatch")
    var executable_count = UInt64(0)
    for index in range(len(segments)):
        ref segment = segments[index]
        executable_count += UInt64(_require_auth_segment(segment, backing_size))
    if executable_count == 0 or executable_count != _auth_uint(
        record, "executable_segment_count"
    ):
        raise _io("max_link_authentication_executable_denominator_mismatch")


def _require_auth_record(
    record: RunnerJsonValue,
    backing: RunnerJsonValue,
) raises OperationFailure:
    closed(
        record,
        [
            "backing_sha256",
            "executable_segment_count",
            "file_device",
            "filesystem_type",
            "load_segment_count",
            "load_segments",
            "mapped_device",
            "path",
            "snapshot_guard",
        ],
    )
    closed(backing, ["byte_count", "path", "sha256"])
    if digest(field(record, "backing_sha256")) != digest(
        field(backing, "sha256")
    ):
        raise _io("max_link_authentication_backing_digest_mismatch")
    if (
        text(field(record, "snapshot_guard"))
        != "inode_extent_mtime_ctime_before_after"
    ):
        raise _io("max_link_authentication_snapshot_guard_invalid")
    if _auth_uint(record, "filesystem_type") > UInt64(UInt32.MAX):
        raise _io("max_link_authentication_filesystem_column_invalid")
    _require_auth_device(field(record, "file_device"))
    _require_auth_device(field(record, "mapped_device"))
    _require_auth_segments(record, _auth_uint(backing, "byte_count"))


def require_mapped_file_authentication(
    current: RunnerJsonValue,
) raises OperationFailure:
    if text(field(current, "query_id")) != _MAPPED_LINK_QUERY_ID:
        raise _io("max_link_authentication_schema_mismatch")
    closed(
        current,
        [
            "application_sha256",
            "consumed_image",
            "failure_stage",
            "loaded_files",
            "mapped_file_authentication",
            "query_id",
            "virtual_system_images",
        ],
    )
    if canonical(field(current, "failure_stage")) != List(
        String("null").as_bytes()
    ):
        raise _io("max_link_authentication_failed_capture_cannot_qualify")
    var records = array(field(current, "mapped_file_authentication"))
    var backings = array(field(current, "loaded_files"))
    if len(records) == 0 or len(records) != len(backings):
        raise _io("max_link_authentication_file_denominator_mismatch")
    for backing_index in range(len(backings)):
        ref backing = backings[backing_index]
        for earlier in range(backing_index):
            if text(field(backings[earlier], "path")) == text(
                field(backing, "path")
            ):
                raise _io("max_link_authentication_file_identity_ambiguous")
        var matches = 0
        for record_index in range(len(records)):
            ref record = records[record_index]
            if text(field(record, "path")) == text(field(backing, "path")):
                matches += 1
                _require_auth_record(record, backing)
        if matches != 1:
            raise _io("max_link_authentication_file_identity_ambiguous")
