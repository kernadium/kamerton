"""Actual compiled producer identity and native cached-forward/backward graph cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.request.request_parsing import (
    _TokenCursor,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_backward_support import _scalar_engine
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _workload,
)
from tests.ordinary.ordinary_cached_forward_tests import (
    _cache_request,
)
from tests.ordinary.ordinary_backward_tests import (
    _backward_request,
    _prepared,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from tests.ordinary.ordinary_forward_tests import (
    _inputs,
    _request,
)
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.max_gpu.max_gpu_resident_prediction_tests import (
    _gpu_sequence_request,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.runner.runner_dispatch_test_support import (
    _parse,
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


def _graph_fixture(
    directory: String, cached: Bool, dtype: String = "fp32"
) raises -> EngineRequest:
    _directory(directory + "/outputs")
    var inputs = _inputs(True)
    var request: EngineRequest
    if cached:
        request = _cache_request(True, dtype)
    else:
        request = _backward_request(dtype, inputs)
    var source = String(from_utf8=_request_bytes(request))
    for declaration in request.expected_outputs():
        source = source.replace(
            '"path":"' + declaration.path() + '"',
            '"path":"outputs/' + declaration.path() + '"',
        )
    request = _parse(source)
    var writes = List[ArtifactWrite]()
    for index in range(len(inputs)):
        writes.append(
            ArtifactWrite(
                inputs[index].reference().path(), inputs[index].bytes(), False
            )
        )
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _assert_actual_snapshot(
    report: _ParsedReport, binary: String, decision_directory: String
) raises:
    var snapshots = _field(report.provenance, "snapshots")
    var snapshot: RunnerJsonValue
    try:
        var cursor = _TokenCursor(snapshots.tokens())
        cursor.take_kind(RunnerJsonTokenKind.array_start)
        snapshot = cursor.take_json_value()
        cursor.take_kind(RunnerJsonTokenKind.array_end)
    except _:
        raise Error("native_process_expected_exactly_one_inline_snapshot")
    var producer = _field(snapshot, "producer_identity")
    var expected_binary_hash = _hash(_read(binary))
    assert_equal(
        _canonical(_field(producer, "build_artifacts")),
        '{"absence_reason":null,"files":[{"path":"kamerton-engine-mojo","sha256":"'
        + expected_binary_hash
        + '"}]}',
    )
    assert_equal(
        _canonical(_field(producer, "implementation")),
        '{"engine_id":"mojo","family_id":"mojo","projection_id":"mojo","registered":true}',
    )
    assert_equal(
        _canonical(_field(snapshot, "protocol_versions")),
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )
    assert_equal(
        _canonical(_field(_field(snapshot, "spec_versions"), "graph")),
        '"residual_swiglu_mlp_v1"',
    )


def _exercise_native_sequence_control_before_artifact_io() raises:
    var context = _context()
    for gpu in [False, True]:
        for corrupt in [False, True]:
            var case_id = ("gpu" if gpu else "cpu") + (
                "-digest" if corrupt else "-malformed"
            )
            var directory = context[1] + "/control-preread-" + case_id
            _directory(directory + "/outputs")
            var inputs = _sequence_inputs(
                '{"forward_count":true,"schema":"kamerton.forward-sequence-control/v1"}'
            )
            var request = _gpu_sequence_request(
                "bf16", inputs
            ) if gpu else _request(False, "fp32", inputs)
            var control = inputs[len(inputs) - 1].copy()
            var bytes = control.bytes()
            if corrupt:
                bytes[0] = bytes[0] ^ UInt8(1)
            var writes = List[ArtifactWrite]()
            writes.append(
                ArtifactWrite(control.reference().path(), bytes^, False)
            )
            writes.append(
                ArtifactWrite("request.json", _request_bytes(request), True)
            )
            # Deliberately do not write parameters or either input: control
            # authentication/admission must win before their missing-file I/O.
            _write_fixture(directory, writes^)
            var expected = Int32(4) if corrupt else Int32(2)
            assert_equal(
                _process(
                    context[0],
                    "forward",
                    directory + "/request.json",
                    directory + "/outputs/report.json",
                ),
                expected,
                case_id,
            )
            var report = _report(directory + "/outputs/report.json")
            assert_equal(report.exit_code, expected, case_id)
            assert_equal(len(report.outputs), 0, case_id)
            assert_equal(
                _canonical(_field(report.protocol_error, "message")),
                '"input_digest_mismatch"' if corrupt else '"invalid_forward_sequence_control"',
                case_id,
            )


def _exercise_native_publish_exact_cache_with_actual_build_identity_when_cached_forward_is_requested() raises:
    # Given: Native parameters, input and target; immutable real build inputs and explicit retained source binding.
    var context = _context()
    var directory = context[1] + "/cached-forward"
    var request = _graph_fixture(directory, True)
    # When: The literal executable produces its output, loss, and actual retained forward cache.
    assert_equal(
        _process(
            context[0],
            "forward",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var engine = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](engine, _workload())
    var execution = _execution("fp32")
    var expected: List[UInt8]
    try:
        _ = runtime.execute_forward(
            [Float32(2.0)],
            request.request_id(),
            ModelLossInput.mse([Float32(0.0)]),
        )
        expected = runtime.export_activation_cache(execution)
    except _:
        raise Error("native_test_reference_cache_failed")
    var report = _report(directory + "/outputs/report.json")
    # Then: The exact cache bytes and actual running-image/governing identities bind the current report.
    assert_equal(_read(directory + "/outputs/activation_cache.stpk"), expected)
    assert_equal(len(report.outputs), 3)
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    _assert_actual_snapshot(report, context[0], context[2])


def _exercise_native_publish_native_gradients_and_build_identity_when_backward_is_requested() raises:
    # Given: One current scalar loss request and authentic parameter/input/target files.
    var context = _context()
    var directory = context[1] + "/backward"
    var request = _graph_fixture(directory, False)
    # When: The literal executable performs native forward and reverse, with no autodiff delegation.
    assert_equal(
        _process(
            context[0],
            "backward",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var expected = _prepared(request, _inputs(True))
    var report = _report(directory + "/outputs/report.json")
    # Then: Full gradient/backward TensorPacks match native API bytes and carry actual inline producer facts.
    for index in range(len(expected)):
        var actual = _read(
            directory + "/" + expected[index].declaration().path()
        )
        assert_equal(actual, expected[index].bytes())
        assert_equal(report.outputs[index].sha256(), _hash(actual))
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    _assert_actual_snapshot(report, context[0], context[2])
