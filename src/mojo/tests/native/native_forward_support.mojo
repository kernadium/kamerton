"""Native scalar forward output and failed-publication process cases."""

from std.collections import (
    List,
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
from kamerton_mojo.runner.types import (
    EngineRequest,
)
from tests.ordinary.ordinary_forward_tests import (
    _inputs,
    _request,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.tensor_view_support import _contiguous, _data_type
from tests.runner.runner_dispatch_test_support import (
    _parse,
)
from tests.runner.runner_tensor_artifacts_tests import (
    _encode,
)
from tests.native.native_process_support import (
    _context,
    _directory,
    _read,
    _report,
    _process,
    _request_bytes,
    _write_fixture,
)


def _forward_fixture(directory: String, corrupt: Bool) raises -> EngineRequest:
    _directory(directory + "/outputs")
    var inputs = _inputs(False)
    var request = _request(False, "fp32", inputs)
    var source = String(from_utf8=_request_bytes(request)).replace(
        '"path":"output.stpk"', '"path":"outputs/output.stpk"'
    )
    request = _parse(source)
    var writes = List[ArtifactWrite]()
    for index in range(len(inputs)):
        var bytes = inputs[index].bytes()
        if corrupt and index == 1:
            bytes[0] ^= UInt8(1)
        writes.append(
            ArtifactWrite(inputs[index].reference().path(), bytes^, False)
        )
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _exercise_native_execute_scalar_forward_and_preserve_outputs_when_publication_is_repeated() raises:
    # Given: Actual native parameter/input TensorPacks and the independently pinned scalar KAT.
    var context = _context()
    var directory = context[1] + "/forward"
    var request = _forward_fixture(directory, False)
    var report_path = directory + "/outputs/report.json"
    # When: One current uncached forward request is processed literally by the native executable.
    assert_equal(
        _process(
            context[0], "forward", directory + "/request.json", report_path
        ),
        Int32(0),
    )
    var actual = _read(directory + "/outputs/output.stpk")
    var expected = _encode(
        "output",
        _contiguous(
            [UInt64(0xBF7AC21D)], [UInt64(1), UInt64(1)], _data_type("fp32")
        ),
    )
    var report = _report(report_path)
    # Then: Actual output words and report bindings are exact; a second publication overwrites nothing.
    assert_equal(actual, expected)
    assert_equal(report.outputs[0].sha256(), _hash(actual))
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    assert_equal(
        _process(
            context[0],
            "forward",
            directory + "/request.json",
            directory + "/outputs/second-report.json",
        ),
        Int32(4),
    )
    assert_equal(_read(directory + "/outputs/output.stpk"), actual)
    var missing = True
    try:
        _ = read_file(
            directory + "/outputs/second-report.json", 16 * 1024 * 1024
        )
        missing = False
    except _:
        pass
    assert_equal(missing, True)


def _exercise_native_commit_failure_report_without_partial_outputs_when_input_checksum_is_wrong() raises:
    # Given: A valid current request whose captured input bytes do not match its declared SHA.
    var context = _context()
    var directory = context[1] + "/checksum-failure"
    var request = _forward_fixture(directory, True)
    var report_path = directory + "/outputs/report.json"
    # When: The literal native process authenticates the complete snapshot before graph execution.
    assert_equal(
        _process(
            context[0], "forward", directory + "/request.json", report_path
        ),
        Int32(4),
    )
    var report = _report(report_path)
    # Then: A canonical IO failure report exists, with zero outputs and no invented predicate or success.
    assert_equal(report.exit_code, Int32(4))
    assert_equal(report.status, "io_or_format_error")
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    assert_equal(len(report.outputs), 0)
    var absent = True
    try:
        _ = read_file(directory + "/outputs/output.stpk", 16 * 1024 * 1024)
        absent = False
    except _:
        pass
    assert_equal(absent, True)
