"""Actual running-image and immutable build-input facts; retained orchestration proves source linkage."""

from std.collections import List
from std.ffi import external_call
from std.sys import get_defined_string, is_defined

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _canonicalize_json_value,
)
from kamerton_mojo.runner.graph.graph_snapshot import (
    _json_value,
)
from kamerton_mojo.runner.native.native_files import read_fd
from kamerton_mojo.runner.mojo_catalog_registration import (
    selected_mojo_catalog_membership,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
    _git_identity,
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import RunnerJsonTokenKind
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    field,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)


def _embedded(index: UInt32) raises OperationFailure -> List[UInt8]:
    var count = external_call["kamerton_mojo_build_input_size", Int64](index)
    if count <= 0 or count > 16 * 1024 * 1024:
        raise _io("invalid_embedded_build_input_size")
    var bytes = List[UInt8]()
    bytes.resize(Int(count), UInt8(0))
    if (
        external_call["kamerton_mojo_build_input_copy", Int64](
            index, bytes.unsafe_ptr(), UInt64(count)
        )
        != count
    ):
        raise _io("embedded_build_input_copy_failed")
    return bytes^


def _digest(bytes: List[UInt8]) raises OperationFailure -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise _io("native_build_input_digest_failed")


def _snapshot_versions(
    value: RunnerJsonValue, refusal: String
) raises OperationFailure -> SnapshotConsumedVersions:
    """Validated spec, file-format and protocol version maps of one record."""
    var spec = canonical(field(value, "spec_versions"))
    var formats = canonical(field(value, "file_format_versions"))
    var protocol = canonical(field(value, "protocol_versions"))
    var result: SnapshotConsumedVersions
    try:
        result = SnapshotConsumedVersions(
            String(from_utf8=spec),
            String(from_utf8=formats),
            String(from_utf8=protocol),
        )
    except _:
        raise _io(refusal)
    result.validate()
    return result


def actual_consumed_versions() raises OperationFailure -> (
    SnapshotConsumedVersions
):
    """Read the semantic maps compiled with the independently verified source tree."""
    return _snapshot_versions(
        _build_metadata(), "invalid_embedded_consumed_versions"
    )


def _build_metadata() raises OperationFailure -> RunnerJsonValue:
    var bytes = _embedded(UInt32(0))
    var value = _json_value(bytes)
    closed(
        value,
        [
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
            "generation_versions",
            "source",
        ],
    )
    if canonical(value) != bytes:
        raise _io("noncanonical_embedded_build_metadata")
    return value^


def actual_generation_versions() raises OperationFailure -> SnapshotConsumedVersions:
    var value = field(_build_metadata(), "generation_versions")
    closed(
        value, ["spec_versions", "file_format_versions", "protocol_versions"]
    )
    return _snapshot_versions(value, "invalid_embedded_generation_versions")


def _executed_application_sha256() raises OperationFailure -> String:
    var path_bytes = List[UInt8]()
    path_bytes.resize(4096, UInt8(0))
    var count = external_call[
        "kamerton_mojo_fs_executed_application_path", Int64
    ](path_bytes.unsafe_ptr(), UInt64(len(path_bytes)))
    if count <= 0:
        raise _io("running_application_path_capture_failed")
    path_bytes.resize(Int(count), UInt8(0))
    var path: String
    try:
        path = String(from_utf8=path_bytes)
    except _:
        raise _io("running_application_path_encoding_failed")
    if not path.endswith("/kamerton-engine-mojo"):
        raise _unimplemented("graph_snapshot_requires_shipped_mojo_executable")
    var fd = external_call[
        "kamerton_mojo_fs_open_executed_application", Int32
    ]()
    if fd < 0:
        raise _io("running_application_capture_failed")
    var bytes: List[UInt8]
    try:
        bytes = read_fd(fd, UInt64(Int.MAX))
    except error:
        _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        raise error
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise _io("running_application_capture_close_failed")
    return _digest(bytes)


def _file(mut bytes: List[UInt8], path: String, digest: String):
    _append_ascii(bytes, '{"absence_reason":null,"files":[{"path":')
    _append_json_string(bytes, path)
    _append_ascii(bytes, ',"sha256":')
    _append_json_string(bytes, digest)
    _append_ascii(bytes, "}]}")


def _compiler(mut bytes: List[UInt8], name: String, version: String):
    _append_ascii(bytes, '{"name":')
    _append_json_string(bytes, name)
    _append_ascii(bytes, ',"version":')
    _append_json_string(bytes, version)
    _append_ascii(bytes, "}")


def actual_snapshot_producer() raises OperationFailure -> (
    MojoSnapshotProducerIdentity
):
    """Do not query HEAD or trust argv as the binary identity; no registration is synthesized."""
    comptime if not (
        is_defined["KAMERTON_CC_VERSION"]()
        and is_defined["KAMERTON_MOJO_VERSION"]()
        and is_defined["KAMERTON_RUST_VERSION"]()
    ):
        raise _unimplemented(
            "graph_snapshot_requires_recorded_actual_build_toolchains"
        )
    else:
        var metadata = _build_metadata()
        _ = actual_consumed_versions()
        var registered = selected_mojo_catalog_membership(_embedded(UInt32(2)))
        var bytes = List[UInt8]()
        _append_ascii(bytes, '{"build_artifacts":')
        _file(bytes, "kamerton-engine-mojo", _executed_application_sha256())
        _append_ascii(bytes, ',"dependency_locks":')
        _file(bytes, "src/rust/Cargo.lock", _digest(_embedded(UInt32(1))))
        _append_ascii(bytes, ',"implementation":{"engine_id":')
        if registered:
            _append_json_string(bytes, "mojo")
        else:
            _append_ascii(bytes, "null")
        _append_ascii(
            bytes, ',"family_id":"mojo","projection_id":"mojo","registered":'
        )
        _append_ascii(bytes, "true" if registered else "false")
        _append_ascii(bytes, '},"source":')
        for byte in canonical(field(metadata, "source")):
            bytes.append(byte)
        _append_ascii(bytes, ',"toolchain":[')
        _compiler(
            bytes, "cc", String(get_defined_string["KAMERTON_CC_VERSION"]())
        )
        _append_ascii(bytes, ",")
        _compiler(
            bytes,
            "mojo",
            String(get_defined_string["KAMERTON_MOJO_VERSION"]()),
        )
        _append_ascii(bytes, ",")
        _compiler(
            bytes,
            "rustc",
            String(get_defined_string["KAMERTON_RUST_VERSION"]()),
        )
        _append_ascii(bytes, "]}")
        return admit_mojo_snapshot_producer(_json_value(bytes))
