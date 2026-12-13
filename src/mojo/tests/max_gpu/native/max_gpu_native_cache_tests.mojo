"""Actual private MAX cache transport/reverse composition; no registration claim.

Producer facts below are codec-only fixtures, not actual build evidence. Actual
same-GPU replay tests transport/structure, not independent numerical accuracy.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.cached_backward_preparation import (
    prepare_cached_backward_artifacts,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest
from tests.ordinary.ordinary_cached_forward_tests import _cache_request
from tests.ordinary.ordinary_backward_tests import _backward_request
from tests.ordinary.ordinary_forward_tests import _inputs, _payload
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _assert_native_replay,
)
from tests.max_gpu.native.max_gpu_native_forward_tests import (
    _assert_forward_shapes,
)
from tests.max_gpu.native.max_gpu_native_backward_tests import (
    _assert_backward_shapes,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _decisions() -> SnapshotConsumedVersions:
    return SnapshotConsumedVersions(
        '{"graph":"unit_graph_v1"}',
        '{"tensorpack":"kamerton:tensorpack:1.0"}',
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )


def _actual_forward(loss: Bool, mode: String) raises -> PreparedGraphArtifacts:
    var value = _value(_fixture())
    var request = _cache_request(loss, mode)
    var inputs = _inputs(loss)
    try:
        return prepare_forward_artifacts(
            request,
            inputs,
            producer=Optional(admit_mojo_snapshot_producer(value)),
            decisions=Optional(_decisions()),
            target=Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        raise Error("unexpected_max_cache_forward:" + error.message())


def _cache_inputs(mode: String) raises -> List[RunnerInputPayload]:
    var source_inputs = _inputs(True)
    var request = _cache_request(True, mode)
    var actual = _actual_forward(True, mode)
    var outputs = actual.outputs()
    var report: List[UInt8]
    var request_sha = _hash(request._source_snapshot())
    try:
        report = encode_success_report(
            request,
            request_sha,
            outputs,
            actual.provenance(),
        )
    except _:
        raise Error("unexpected_max_cache_report_refusal")
    var inputs = List[RunnerInputPayload]()
    inputs.append(
        RunnerInputPayload(
            source_inputs[0].reference(), source_inputs[0].bytes()
        )
    )
    inputs.append(
        RunnerInputPayload(
            source_inputs[2].reference(), source_inputs[2].bytes()
        )
    )
    inputs.append(
        _payload("activation_cache", outputs[len(outputs) - 1].bytes())
    )
    inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "activation_cache_report",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "forward-report.json",
                String(len(report)),
                _hash(report),
            ),
            report^,
        )
    )
    return inputs^


def _cached_request(
    mode: String, inputs: List[RunnerInputPayload]
) raises -> EngineRequest:
    var request = _backward_request(mode, _inputs(True))
    request._verb = "backward-from-cache"
    request._inputs = List[ArtifactReference]()
    for index in range(len(inputs)):
        request._inputs.append(inputs[index].reference())
    var bytes: List[UInt8]
    try:
        bytes = _canonical_request_bytes(request)
    except _:
        raise Error("invalid_max_cached_backward_fixture")
    return _parse(String(from_utf8=bytes))


def _actual_cached_backward(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> PreparedGraphArtifacts:
    var value = _value(_fixture())
    try:
        return prepare_cached_backward_artifacts(
            request,
            inputs,
            admit_mojo_snapshot_producer(value),
            _decisions(),
            Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        raise Error("unexpected_max_cached_backward:" + error.message())


def _exercise(mode: String) raises:
    for loss in [False, True]:
        var request = _cache_request(loss, mode)
        var actual = _actual_forward(loss, mode)
        var repeated = _actual_forward(loss, mode)
        var outputs = actual.outputs()
        assert_equal(len(outputs), 3 if loss else 2)
        _assert_native_replay(request, outputs, repeated.outputs())
        _assert_forward_shapes(request, outputs, loss)
        assert_equal(Bool(actual.provenance()), True)
        assert_equal(Bool(repeated.provenance()), True)
    # Both calls restore a fresh MAX owner from these actual cache bytes and
    # their authenticated actual forward report; no CPU arithmetic is a judge.
    var inputs = _cache_inputs(mode)
    var request = _cached_request(mode, inputs)
    var actual = _actual_cached_backward(request, inputs)
    var repeated = _actual_cached_backward(request, inputs)
    var outputs = actual.outputs()
    assert_equal(len(outputs), 2)
    _assert_native_replay(request, outputs, repeated.outputs())
    _assert_backward_shapes(request, outputs)
    assert_equal(Bool(actual.provenance()), True)
    assert_equal(Bool(repeated.provenance()), True)


def test_should_transport_and_reverse_cache_when_actual_max_storage_is_fp32() raises:
    # Given: A real fp32 MAX forward cache and authenticated artifact transport.
    # When: The private native cache adapter consumes its actual retained cache.
    _exercise("fp32")
    # Then: Same-GPU replay and structure hold; accuracy remains NoEvidence.


def test_should_transport_and_reverse_cache_when_actual_max_storage_is_bf16() raises:
    # Given: A real bf16 MAX forward cache and authenticated artifact transport.
    # When: The private native cache adapter consumes its actual retained cache.
    _exercise("bf16")
    # Then: Same-GPU replay and structure hold; accuracy remains NoEvidence.


def test_should_refuse_before_authority_restoration_when_retained_cache_bytes_change() raises:
    # Given: A retained actual MAX cache whose authenticated byte image is mutated.
    var value = _value(_fixture())
    var inputs = _cache_inputs("fp32")
    var request = _cached_request("fp32", inputs)
    inputs[2]._bytes[0] ^= UInt8(1)
    var code = Int32(-1)
    var disposition = UInt8(0)
    # When: The private cached-backward adapter authenticates its supplied artifacts.
    try:
        _ = prepare_cached_backward_artifacts(
            request,
            inputs,
            admit_mojo_snapshot_producer(value),
            _decisions(),
            Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        code = error.exit_code()
        disposition = error.cache_disposition()
    # Then: Format refusal preserves cache authority and publishes no reverse output.
    assert_equal(code, Int32(4))
    assert_equal(disposition, UInt8(1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
