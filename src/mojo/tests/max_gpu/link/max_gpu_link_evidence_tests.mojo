"""Pure CPU current-PID transport controls; never capability observations."""

from std.ffi import external_call
from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    MaxGpuActualLinkClosure,
    MaxLinkTransportHandle,
    MaxGpuLinkedImage,
    capture_max_gpu_link_closure,
    encode_max_gpu_link_closure,
    _MAX_APPLICATION_SNAPSHOT_BYTES,
    _read_link_fd,
    _read_link_fd_with_limit,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_link_authentication import (
    require_mapped_file_authentication,
    _auth_word,
)
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    capture_max_gpu_compiled_non_use,
    _require_recaptured_link_closure,
)
from tests.max_gpu.link.max_gpu_link_unit_fixtures import (
    _schema_only_authentication_record,
    _schema_only_current_link,
)


def test_should_capture_actual_files_when_current_cpu_image_is_observed() raises:
    # Given: the actual host process, with no device query/import.
    # When: loaded mappings and no-symlink file identities are captured.
    var result = capture_max_gpu_link_closure()
    if result.failure_stage:
        raise Error(
            "actual_host_link_capture_failed:" + result.failure_stage.value()
        )
    # Then: retain exact actual image/file/virtual-segment byte identities.
    assert_equal(len(result.application_bytes) > 0, True)
    assert_equal(len(result.images) > 0, True)
    for image in result.images:
        assert_equal(image.path.startswith("/"), True)
        assert_equal(image.byte_count > 0, True)
        assert_equal(image.sha256.byte_length(), 64)
    var bytes: List[UInt8]
    try:
        bytes = canonical(encode_max_gpu_link_closure(result))
    except error:
        raise Error("actual_host_link_evidence_failed:" + error.message())
    print("ACTUAL_HOST_LINK_EVIDENCE", String(from_utf8=bytes))
    try:
        require_mapped_file_authentication(_json_value(bytes))
    except error:
        raise Error("actual_host_link_authentication_failed:" + error.message())


def test_should_preserve_failure_when_actual_link_evidence_is_missing() raises:
    # Given: an explicit fixture capture failure, never a capability fact.
    var result = MaxGpuActualLinkClosure(
        List[UInt8](),
        List[MaxGpuLinkedImage](),
        List[MaxGpuLinkedImage](),
        List[UInt8](),
        Optional(String("host-fixture-query-failure")),
    )
    var bytes: List[UInt8]
    # When: the candidate evidence is encoded.
    try:
        bytes = canonical(encode_max_gpu_link_closure(result))
    except error:
        raise Error("host_fixture_link_evidence_failed:" + error.message())
    # Then: failure/null is retained without inventing a negative predicate.
    assert_equal(
        String(from_utf8=bytes),
        '{"application_sha256":null,"consumed_image":null,"failure_stage":"host-fixture-query-failure","loaded_files":[],"mapped_file_authentication":[],"query_id":"max_current_image_mapped_immutable_and_backing_files_v1","virtual_system_images":[]}',
    )


def _memfd_four_bytes(var name: String) raises -> Int32:
    var fd = external_call["memfd_create", Int32](
        name.as_c_string_span().ptr(), UInt32(1)
    )
    assert_equal(fd >= 0, True)
    var bytes: List[UInt8] = [127, 69, 76, 70]
    assert_equal(
        external_call["kamerton_mojo_fs_write", Int64](
            fd, bytes.unsafe_ptr(), UInt64(4)
        ),
        4,
    )
    return fd


def test_should_refuse_oversize_when_owned_extent_exceeds_reader_limit() raises:
    # Given: four owned bytes and the same reader with a three-byte unit bound.
    # This is limit/close branch coverage, not a 256MiB physical-file observation.
    var fd = _memfd_four_bytes("mojo-oversize-application-unit-fixture")
    assert_equal(_MAX_APPLICATION_SNAPSHOT_BYTES, UInt64(256 * 1024 * 1024))
    var refused = False
    # When: the same owning application reader observes an over-budget extent.
    try:
        _ = _read_link_fd_with_limit(fd, UInt64(3))
    except error:
        refused = True
        assert_equal(error.exit_code(), 4)
        assert_equal(error.is_unimplemented(), False)
        assert_equal(error.message(), "native_file_extent_invalid")
    # Then: typed failure precedes allocation and still closes the owned fd.
    assert_equal(refused, True)
    assert_equal(external_call["kamerton_mojo_fs_size", Int64](fd), -1)


def test_should_refuse_truncation_when_application_descriptor_cannot_supply_extent() raises:
    # Given: a small memfd fixture positioned at EOF after declaring 4 bytes.
    var fd = _memfd_four_bytes("mojo-truncated-application-unit-fixture")
    var size = external_call["kamerton_mojo_fs_size", Int64](fd)
    assert_equal(size, 4)
    # Linux/POSIX SEEK_SET=0; moving this private fd to EOF lets the reader
    # observe a positive declared extent with zero readable bytes remaining.
    assert_equal(external_call["lseek", Int64](fd, size, Int32(0)), size)
    var refused = False
    # When: the declared positive extent is followed by immediate EOF.
    try:
        _ = _read_link_fd(fd)
    except error:
        refused = True
        assert_equal(error.exit_code(), 4)
        assert_equal(error.is_unimplemented(), False)
        assert_equal(error.message(), "native_file_snapshot_truncated")
    # Then: no partial bytes are accepted and the owning reader closes its fd.
    assert_equal(refused, True)
    assert_equal(external_call["kamerton_mojo_fs_size", Int64](fd), -1)


def test_should_accept_schema_when_all_immutable_and_excluded_extents_are_counted() raises:
    # Given: synthetic private columns with separate device namespaces.
    var current = _schema_only_current_link(
        _schema_only_authentication_record()
    )
    # When: the mandatory current-only v2 reader checks every backing and extent.
    try:
        require_mapped_file_authentication(
            _json_value(List(current.as_bytes()))
        )
    except error:
        raise Error("schema_only_positive_refused:" + error.message())
    # Then: only schema admission passed; null image cannot qualify GPU non-use.
    assert_equal(current.find('"consumed_image":null') >= 0, True)


def test_should_refuse_schema_when_record_or_executable_coverage_is_incomplete() raises:
    # Given: missing record, missing PF_X, W+X, false exclusion and digest mutations.
    var record = _schema_only_authentication_record()
    var admitted = _schema_only_current_link(record)
    var damaged: List[String] = [
        _schema_only_current_link(""),
        admitted.replace('"mapped_file_authentication":[' + record + "],", ""),
        _schema_only_current_link(
            record.replace(
                '"load_segment_count":"2"', '"load_segment_count":"3"'
            )
        ),
        _schema_only_current_link(
            record.replace(
                '"executable_segment_count":"1"',
                '"executable_segment_count":"2"',
            )
        ),
        _schema_only_current_link(
            record.replace('"elf_flags":"5"', '"elf_flags":"7"')
        ),
        _schema_only_current_link(
            record.replace('"elf_flags":"5"', '"elf_flags":"4"')
        ),
        _schema_only_current_link(
            record.replace(
                '"classification":"immutable_file_bytes"',
                '"classification":"originally_writable_data"',
            )
        ),
        _schema_only_current_link(
            record.replace(
                '"backing_sha256":"' + String("0") * 64,
                '"backing_sha256":"' + String("1") * 64,
            )
        ),
        admitted.replace(
            "max_current_image_mapped_immutable_and_backing_files_v1",
            "max_current_image_and_mapped_link_files_v1",
        ),
    ]
    var expected: List[String] = [
        "max_link_authentication_file_denominator_mismatch",
        "incomplete_or_unknown_snapshot_json_object",
        "max_link_authentication_load_denominator_mismatch",
        "max_link_authentication_executable_denominator_mismatch",
        "max_link_authentication_load_flags_invalid",
        "max_link_authentication_executable_denominator_mismatch",
        "max_link_authentication_classification_invalid",
        "max_link_authentication_backing_digest_mismatch",
        "max_link_authentication_schema_mismatch",
    ]
    for index in range(len(damaged)):
        print("PRIVATE_AUTHENTICATION_REFUSAL_CASE", expected[index])
        var refused = False
        # When: the same mandatory reader observes each concrete mutation.
        try:
            require_mapped_file_authentication(
                _json_value(List(damaged[index].as_bytes()))
            )
        except error:
            refused = True
            assert_equal(error.exit_code(), 4)
            assert_equal(error.is_unimplemented(), False)
            assert_equal(error.message(), expected[index])
        # Then: no missing/excluded executable extent or old query is admitted.
        assert_equal(refused, True)


def test_should_preserve_typed_cause_when_loaded_file_capture_is_partial() raises:
    # Given: each owning loop failure family with intentionally unfinished JSON.
    var stages: List[String] = [
        "max_link_path_encoding_unavailable",
        "max_virtual_link_bytes_unavailable",
        "max_link_file_extent_invalid:path=/fixture:extent=-1",
        "max_link_file_snapshot_truncated:path=/fixture:extent=16",
        "max_link_authentication_transport_word_unavailable",
        "max_link_authentication_segment_census_invalid",
        "max_link_image_kind_invalid",
    ]
    # When: capture encoding and the production non-use error boundary observe it.
    for stage in stages:
        var closure = MaxGpuActualLinkClosure(
            List[UInt8](),
            List[MaxGpuLinkedImage](),
            List[MaxGpuLinkedImage](),
            List(String("[{},").as_bytes()),
            Optional(stage),
        )
        var evidence = capture_max_gpu_compiled_non_use(closure)
        # Then: partial bytes cannot replace the typed stage with a parser error.
        assert_equal(Bool(evidence.failure_stage), True)
        assert_equal(
            evidence.failure_stage.value(),
            "max_compiled_current_link_capture_incomplete:" + stage,
        )
        var refused = False
        try:
            require_mapped_file_authentication(
                _json_value(evidence.current_link_bytes)
            )
        except error:
            refused = True
            assert_equal(
                error.message(),
                "max_link_authentication_failed_capture_cannot_qualify",
            )
        assert_equal(refused, True)


def test_should_refuse_word_when_native_selector_is_unavailable() raises:
    # Given: an actual CPU-only loader capture and an undefined private selector.
    var handle = external_call[
        "kamerton_mojo_max_link_capture", Optional[MaxLinkTransportHandle]
    ]()
    assert_equal(Bool(handle), True)
    var refused = False
    var message = String("")
    # When: the same production word reader receives native -1, not a fake stage.
    try:
        _ = _auth_word(handle.value(), UInt32(11), UInt32(0))
    except error:
        refused = True
        message = error.message()
    external_call["kamerton_mojo_max_link_release", NoneType](handle.value())
    # Then: the exact typed transport refusal survives and the handle is released.
    assert_equal(refused, True)
    assert_equal(message, "max_link_authentication_transport_word_unavailable")


def test_should_preserve_recapture_columns_when_synthetic_closure_is_unchanged() raises:
    # Given: synthetic byte-comparison columns, not a qualified first capture.
    var closure = MaxGpuActualLinkClosure(
        List[UInt8](),
        List[MaxGpuLinkedImage](),
        List[MaxGpuLinkedImage](),
        List(String("[]").as_bytes()),
        Optional[String](),
    )
    var expected: List[UInt8]
    try:
        expected = canonical(encode_max_gpu_link_closure(closure))
    except error:
        raise Error("synthetic_recapture_columns_invalid:" + error.message())
    # When: the production requalification boundary checks equal captured bytes.
    try:
        _require_recaptured_link_closure(closure, expected)
    except error:
        raise Error("synthetic_recapture_columns_refused:" + error.message())
    # Then: byte agreement alone remains null-image, nonqualification evidence.
    assert_equal(
        String(from_utf8=expected).find('"consumed_image":null') >= 0, True
    )


def test_should_preserve_typed_stage_when_requalification_capture_fails() raises:
    # Given: a synthetic failed second capture after unrelated retained columns.
    # No first-capture authority or actual PID is manufactured by these fixtures.
    var stage = String("max_link_file_snapshot_changed_after_hash")
    var closure = MaxGpuActualLinkClosure(
        List[UInt8](),
        List[MaxGpuLinkedImage](),
        List[MaxGpuLinkedImage](),
        List(String("[{},").as_bytes()),
        Optional(stage),
    )
    var expected = List(
        String("unqualified-first-capture-unit-columns").as_bytes()
    )
    var refused = False
    # When: the exact recapture boundary used by bind sees its capture failure.
    try:
        _require_recaptured_link_closure(closure, expected)
    except error:
        refused = True
        assert_equal(error.exit_code(), 4)
        assert_equal(error.is_unimplemented(), False)
        assert_equal(
            error.message(),
            "max_compiled_current_link_capture_incomplete:" + stage,
        )
    # Then: second capture retains its typed cause before byte comparison/parsing.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
