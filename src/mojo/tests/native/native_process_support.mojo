"""Literal child-process invocation, canonical request/report reads and atomic fixture writes."""

from std.collections import (
    List,
)
from std.ffi import (
    external_call,
)
from std.sys import (
    argv,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.native.native_files import (
    read_file,
)
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    native_cwd,
)
from kamerton_mojo.runner.native.native_publication import (
    NativeArtifactWriter,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
    _parse_canonical_report,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
)


def _context() raises -> Tuple[String, String, String]:
    var args = argv()
    if len(args) < 4:
        raise Error(
            "native_process_test_requires_binary_and_fresh_fixture_directory"
        )
    var cwd: String
    try:
        cwd = native_cwd()
        return (
            absolute_path(cwd, String(args[1])),
            absolute_path(cwd, String(args[2])),
            absolute_path(cwd, String(args[3])),
        )
    except _:
        raise Error("invalid_native_process_test_context")


def _directory(var absolute: String) raises:
    if (
        external_call["kamerton_mojo_fs_create_directories", Int32](
            absolute.as_c_string_span().ptr()
        )
        != 0
    ):
        raise Error("native_test_directory_creation_failed")


def _read(path: String) raises -> List[UInt8]:
    try:
        return read_file(path, 16 * 1024 * 1024)
    except _:
        raise Error("native_test_file_read_failed:" + path)


def _report(path: String) raises -> _ParsedReport:
    var bytes = _read(path)
    try:
        return _parse_canonical_report(bytes)
    except _:
        raise Error("native_test_report_not_current_canonical_json")


def _process(
    var binary: String,
    var verb: String,
    var request: String,
    var report: String,
) raises -> Int32:
    var result = external_call["kamerton_mojo_test_process", UInt64](
        binary.as_c_string_span().ptr(),
        verb.as_c_string_span().ptr(),
        request.as_c_string_span().ptr(),
        report.as_c_string_span().ptr(),
    )
    if result == UInt64.MAX:
        raise Error("native_test_child_process_failed")
    assert_equal(UInt32(result & UInt64(UInt32.MAX)), UInt32(0))
    return Int32(result >> 32)


def _request_bytes(request: EngineRequest) raises -> List[UInt8]:
    try:
        return _canonical_request_bytes(request)
    except _:
        raise Error("native_test_request_canonicalization_failed")


def _write_fixture(directory: String, var writes: List[ArtifactWrite]) raises:
    # Test-input byte capture only. request.json is the fixture commit marker, not an EngineReport.
    var writer: NativeArtifactWriter
    try:
        writer = NativeArtifactWriter(directory, directory)
    except _:
        raise Error("native_test_fixture_writer_creation_failed")
    try:
        _ = writer.publish_create_once(directory, writes^)
    except _:
        raise Error("native_test_fixture_publication_failed")
