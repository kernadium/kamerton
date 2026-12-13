"""Authenticate the harness source carrier against actual immutable build inputs."""

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    native_environment,
    require_contained,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    _build_metadata,
    actual_consumed_versions,
)
from kamerton_mojo.runner.session.controls import canonical_object, integer
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    field,
    text,
    equal,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    require_snapshot_versions,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.runner.graph.graph_snapshot import _json_value


def authenticate_source(
    directory: String,
) raises OperationFailure -> RunnerJsonValue:
    var reference = native_environment("KAMERTON_SOURCE_BINDING_REFERENCE")
    if not reference:
        raise _io("session_source_reference_absent")
    var bytes = List[UInt8]()
    _append_ascii(bytes, reference.value())
    var record = canonical_object(bytes)
    closed(record, ["path", "byte_count", "sha256"])
    if text(field(record, "path")) != "source-binding.json":
        raise _io("session_source_reference_path_differs")
    var count: UInt64
    try:
        count = integer(field(record, "byte_count"), UInt64(16 * 1024 * 1024))
    except _:
        raise _io("session_source_reference_extent_invalid")
    if count == 0:
        raise _io("session_source_reference_empty")
    bytes = read_file(absolute_path(directory, "source-binding.json"), count)
    if UInt64(len(bytes)) != count:
        raise _io("session_source_reference_extent_differs")
    var observed: String
    try:
        observed = _sha256_hex(bytes)
    except _:
        raise _io("session_source_digest_failed")
    if observed != text(field(record, "sha256")):
        raise _io("session_source_reference_digest_differs")
    var carrier = canonical_object(bytes)
    closed(
        carrier,
        [
            "source_commit",
            "source_tree",
            "source_object_format",
            "source_input_paths",
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        ],
    )
    var source = field(_build_metadata(), "source")
    try:
        equal(
            field(carrier, "source_commit"),
            field(source, "commit"),
            "session_source_commit",
        )
        equal(
            field(carrier, "source_tree"),
            field(source, "tree"),
            "session_source_tree",
        )
        equal(
            field(carrier, "source_input_paths"),
            field(source, "roots"),
            "session_source_paths",
        )
        require_snapshot_versions(carrier, actual_consumed_versions())
    except _:
        raise _io("session_source_binding_differs_from_compiled_inputs")
    if text(field(carrier, "source_object_format")) != "sha1":
        raise _io("session_source_object_format_differs")
    return carrier^


def committed_report_reference(
    directory: String,
    report_path: String,
) raises OperationFailure -> List[UInt8]:
    require_contained(directory, report_path)
    var bytes = read_file(report_path, UInt64(16 * 1024 * 1024))
    var report = canonical_object(bytes)
    if text(field(report, "status")) != "success":
        raise _io("session_committed_report_not_success")
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise _io("session_report_digest_failed")
    var reference = List[UInt8]()
    _append_ascii(
        reference,
        '{"name":"report","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":',
    )
    _append_json_string(
        reference, String(report_path[byte = len(directory.as_bytes()) + 1 :])
    )
    _append_ascii(reference, ',"byte_count":')
    _append_json_string(reference, String(len(bytes)))
    _append_ascii(reference, ',"sha256":')
    _append_json_string(reference, digest)
    _append_ascii(reference, "}")
    return canonical(_json_value(reference))
