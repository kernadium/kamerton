"""Immutable native cache replay, preflight refusal, consumption and dump cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.native.native_files import (
    read_file,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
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
from tests.byte_support import _bytes
from tests.ordinary.ordinary_forward_tests import (
    _inputs,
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
from tests.native import native_process_support as process
from tests.native.native_graph_support import (
    _graph_fixture,
    _assert_actual_snapshot,
)


def _cache_producer(
    directory: String, binary: String, dtype: String = "fp32"
) raises -> String:
    var producer = directory + "/producer"
    _ = _graph_fixture(producer, True, dtype)
    assert_equal(
        process._process(
            binary,
            "forward",
            producer + "/request.json",
            producer + "/outputs/report.json",
        ),
        Int32(0),
    )
    return producer


def _write_cached_backward_fixture(
    directory: String,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
) raises:
    var writes = List[ArtifactWrite]()
    for index in range(len(inputs)):
        writes.append(
            ArtifactWrite(
                inputs[index].reference().path(), inputs[index].bytes(), False
            )
        )
    writes.append(
        ArtifactWrite("request.json", process._request_bytes(request), True)
    )
    process._write_fixture(directory, writes^)


def _cached_backward_fixture(
    directory: String,
    producer: String,
    binary: String,
    target_bits: UInt64,
    wrong_build: Bool,
) raises -> EngineRequest:
    process._directory(directory + "/outputs")
    var ordinary = _inputs(True)
    var target = _encode(
        "target",
        _contiguous([target_bits], [UInt64(1), UInt64(1)], _data_type("fp32")),
    )
    var cache = process._read(producer + "/outputs/activation_cache.stpk")
    var report_bytes = process._read(producer + "/outputs/report.json")
    if wrong_build:
        var source = String(from_utf8=report_bytes)
        source = source.replace(_hash(process._read(binary)), String("1") * 64)
        report_bytes = _bytes(source)
    var inputs = List[RunnerInputPayload]()
    inputs.append(ordinary[0].copy())
    inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "target",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "target.stpk",
                String(len(target)),
                _hash(target),
            ),
            target^,
        )
    )
    inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "activation_cache",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "activation_cache.stpk",
                String(len(cache)),
                _hash(cache),
            ),
            cache^,
        )
    )
    inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "activation_cache_report",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "activation-cache-report.json",
                String(len(report_bytes)),
                _hash(report_bytes),
            ),
            report_bytes^,
        )
    )
    var request = _backward_request("fp32", ordinary)
    request._verb = "backward-from-cache"
    request._inputs = List[ArtifactReference]()
    for index in range(len(inputs)):
        request._inputs.append(inputs[index].reference())
    var source = String(from_utf8=process._request_bytes(request))
    for declaration in request.expected_outputs():
        source = source.replace(
            '"path":"' + declaration.path() + '"',
            '"path":"outputs/' + declaration.path() + '"',
        )
    request = _parse(source)
    _write_cached_backward_fixture(directory, request, inputs)
    return request^


def _assert_cached_failure(
    case_name: String,
    target_bits: UInt64,
    wrong_build: Bool,
    code: Int32,
    consumed: Bool,
) raises:
    # Given: A real same-image cache plus one precise semantic, prevalidation, or numerical mutation.
    var context = process._context()
    var root = context[1] + "/" + case_name
    var producer = _cache_producer(root, context[0])
    var directory = root + "/consumer"
    var request = _cached_backward_fixture(
        directory, producer, context[0], target_bits, wrong_build
    )
    var cache = process._read(directory + "/activation_cache.stpk")
    # When: The literal executable authenticates, restores when allowed, and enters backward only as appropriate.
    assert_equal(
        process._process(
            context[0],
            "backward-from-cache",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        code,
    )
    var report = process._report(directory + "/outputs/report.json")
    var message = _canonical(_field(report.protocol_error, "message"))
    # Then: No partial outputs exist; the actual authority disposition and immutable bytes remain observable.
    assert_equal(report.exit_code, code)
    assert_equal(len(report.outputs), 0)
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    assert_equal("authority was consumed" in message, consumed)
    assert_equal("authority is unchanged" in message, not consumed)
    assert_equal(process._read(directory + "/activation_cache.stpk"), cache)
    for role in ["gradient_snapshot", "backward_output"]:
        var absent = True
        try:
            _ = read_file(
                directory + "/outputs/" + role + ".stpk", 16 * 1024 * 1024
            )
            absent = False
        except _:
            pass
        assert_equal(absent, True)


def _assert_cache_dump(dtype: String) raises:
    # Given: Original same-build forward cache/report files, with no supplied parameters or ambient input discovery.
    var context = process._context()
    var root = context[1] + "/cache-dump-" + dtype
    var producer = _cache_producer(root, context[0], dtype)
    var directory = root + "/dump"
    process._directory(directory + "/outputs")
    var cache = process._read(producer + "/outputs/activation_cache.stpk")
    var report_bytes = process._read(producer + "/outputs/report.json")
    var references = List[ArtifactReference]()
    references.append(
        ArtifactReference(
            "activation_cache",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "cache.stpk",
            String(len(cache)),
            _hash(cache),
        )
    )
    references.append(
        ArtifactReference(
            "activation_cache_report",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "producer.json",
            String(len(report_bytes)),
            _hash(report_bytes),
        )
    )
    var request = _cache_request(True, dtype)
    request._verb = "dump-activations"
    request._inputs = references^
    request._expected_outputs = List[OutputDeclaration]()
    request._expected_outputs.append(
        OutputDeclaration(
            "activation_cache",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "outputs/activation_cache.stpk",
        )
    )
    request = _parse(String(from_utf8=process._request_bytes(request)))
    var writes = List[ArtifactWrite]()
    writes.append(ArtifactWrite("cache.stpk", cache.copy(), False))
    writes.append(ArtifactWrite("producer.json", report_bytes.copy(), False))
    writes.append(
        ArtifactWrite("request.json", process._request_bytes(request), True)
    )
    process._write_fixture(directory, writes^)
    # When: The literal dump process authenticates and republishes bytes, without graph execution or conversion.
    assert_equal(
        process._process(
            context[0],
            "dump-activations",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var source_report = process._report(producer + "/outputs/report.json")
    var dumped_report = process._report(directory + "/outputs/report.json")
    # Then: Exact payload bytes and original numerical producer identity/tuple survive; input report stays linked.
    assert_equal(
        process._read(directory + "/outputs/activation_cache.stpk"),
        cache,
    )
    assert_equal(process._read(directory + "/cache.stpk"), cache)
    assert_equal(process._read(directory + "/producer.json"), report_bytes)
    assert_equal(
        _canonical(_field(dumped_report.provenance, "snapshots")),
        _canonical(_field(source_report.provenance, "snapshots")),
    )
    assert_equal(dumped_report.inputs[1].sha256(), _hash(report_bytes))
    assert_equal(
        dumped_report.request_sha256, _hash(request._source_snapshot())
    )
    assert_equal(dumped_report.outputs[0].sha256(), _hash(cache))


def _exercise_native_replay_identical_cached_gradients_when_immutable_cache_is_restored_by_fresh_processes() raises:
    # Given: One actual same-build forward producer and relocatable immutable artifacts.
    var context = process._context()
    var root = context[1] + "/cached-backward"
    var producer = _cache_producer(root, context[0])
    var source_cache = process._read(
        producer + "/outputs/activation_cache.stpk"
    )
    var ordinary = _inputs(True)
    var expected = _prepared(_backward_request("fp32", ordinary), ordinary)
    # When: Two distinct literal child processes restore the same bytes, never replaying forward internally.
    for name in ["first", "replay"]:
        var directory = root + "/" + name
        var request = _cached_backward_fixture(
            directory, producer, context[0], UInt64(0), False
        )
        assert_equal(
            process._process(
                context[0],
                "backward-from-cache",
                directory + "/request.json",
                directory + "/outputs/report.json",
            ),
            Int32(0),
        )
        var report = process._report(directory + "/outputs/report.json")
        # Then: Both full gradient/backward payloads equal ordinary native backward; cache bytes never change.
        for index in range(len(expected)):
            var actual = process._read(
                directory + "/outputs/" + expected[index].declaration().path()
            )
            assert_equal(actual, expected[index].bytes())
            assert_equal(report.outputs[index].sha256(), _hash(actual))
        assert_equal(report.request_sha256, _hash(request._source_snapshot()))
        assert_equal(
            process._read(directory + "/activation_cache.stpk"),
            source_cache,
        )
        _assert_actual_snapshot(report, context[0], context[2])
    assert_equal(
        process._read(producer + "/outputs/activation_cache.stpk"),
        source_cache,
    )


def _exercise_native_preserve_cache_authority_when_producer_build_is_incompatible() raises:
    # Case: Shared process case changes only a lawful binary identity and expects semantic refusal.
    _assert_cached_failure(
        "cached-wrong-build", UInt64(0), True, Int32(2), False
    )


def _exercise_native_preserve_cache_authority_when_target_is_nonfinite_before_execution() raises:
    # Case: Shared process case supplies a correctly encoded FP32 NaN target before numerical work.
    _assert_cached_failure(
        "cached-prevalidation", UInt64(0x7FC00000), False, Int32(3), False
    )


def _exercise_native_consume_cache_authority_when_finite_target_overflows_during_backward() raises:
    # Case: Shared process case supplies finite MAX FP32 whose MSE numerical work overflows.
    _assert_cached_failure(
        "cached-numerical-failure", UInt64(0x7F7FFFFF), False, Int32(3), True
    )


def _exercise_native_preserve_original_bytes_and_producer_when_fp32_or_bf16_cache_is_dumped() raises:
    # Case: Native table rows exercise each actual storage grammar with stable failure identity.
    for dtype in ["fp32", "bf16"]:
        try:
            _assert_cache_dump(dtype)
        except error:
            raise Error("native_cache_dump_row:" + dtype + ":" + String(error))
