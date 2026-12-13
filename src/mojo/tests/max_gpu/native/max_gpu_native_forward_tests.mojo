"""Actual authenticated ordinary MAX request outputs, not public registration."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from tests.ordinary.ordinary_cached_forward_tests import _cache_request
from tests.ordinary.ordinary_forward_tests import _inputs, _request
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _assert_native_record,
    _assert_native_replay,
    _native_configuration,
    _native_output_pack,
)


def _assert_forward_shapes(
    request: EngineRequest, outputs: List[RunnerOutputPayload], has_loss: Bool
) raises:
    var configuration = _native_configuration(request)
    var workload = configuration._workload.value()
    var model = configuration.model_configuration()
    var output = _native_output_pack(outputs[1 if has_loss else 0], 1)
    _assert_native_record(
        output,
        "output",
        [UInt64(workload.batch_size()), UInt64(model.output_width())],
        configuration._execution.compute_data_type().identifier(),
    )
    if has_loss:
        _assert_native_record(
            _native_output_pack(outputs[0], 1), "loss", [], "fp32"
        )


def _exercise(mode: String) raises:
    for has_loss in [False, True]:
        var inputs = _inputs(has_loss)
        var request = _request(has_loss, mode, inputs)
        var outputs: List[RunnerOutputPayload]
        var repeated: List[RunnerOutputPayload]
        var has_provenance: Bool
        var replay_has_provenance: Bool
        try:
            var actual = prepare_forward_artifacts(
                request, inputs, target=Optional(ExecutionTarget.max_gpu())
            )
            outputs = actual.outputs()
            has_provenance = Bool(actual.provenance())
            var replay = prepare_forward_artifacts(
                request, inputs, target=Optional(ExecutionTarget.max_gpu())
            )
            repeated = replay.outputs()
            replay_has_provenance = Bool(replay.provenance())
        except error:
            raise Error("max_ordinary_forward_refused:" + error.message())
        assert_equal(has_provenance, False)
        assert_equal(replay_has_provenance, False)
        assert_equal(len(outputs), 2 if has_loss else 1)
        _assert_native_replay(request, outputs, repeated)
        _assert_forward_shapes(request, outputs, has_loss)


def test_should_prepare_output_and_loss_artifacts_when_max_forward_uses_fp32() raises:
    # Given: The helper authenticates output-only and loss-bearing fp32 requests.
    # When: The actual MAX forward preparation produces both artifact sets.
    _exercise("fp32")
    # Then: Same-GPU replay and structure hold; scalar accuracy has no independent evidence.


def test_should_prepare_output_and_loss_artifacts_when_max_forward_uses_bf16() raises:
    # Given: The helper authenticates output-only and loss-bearing bf16 requests.
    # When: The actual MAX forward preparation produces both artifact sets.
    _exercise("bf16")
    # Then: Same-GPU replay and structure hold; scalar accuracy has no independent evidence.


def test_should_refuse_forward_when_cache_output_has_no_producer_binding() raises:
    # Given: An authenticated forward request asks for a deferred cache output.
    var inputs = _inputs(False)
    var request = _cache_request(False, "fp32")
    var refusal = String("not_refused")
    # When: MAX GPU preparation authenticates its producer requirements.
    try:
        _ = prepare_forward_artifacts(
            request, inputs, target=Optional(ExecutionTarget.max_gpu())
        )
    except error:
        refusal = error.message()
    # Then: Missing cache bindings are refused before device execution.
    assert_equal(
        refusal,
        "forward_cache_requires_actual_producer_and_decision_bindings",
    )


def test_should_refuse_forward_when_authenticated_input_bytes_change() raises:
    # Given: The forward input bytes are changed after request authentication.
    var inputs = _inputs(False)
    var request = _request(False, "fp32", inputs)
    inputs[1]._bytes[0] ^= UInt8(1)
    var refusal = String("not_refused")
    # When: MAX GPU preparation rechecks the retained input snapshot.
    try:
        _ = prepare_forward_artifacts(
            request, inputs, target=Optional(ExecutionTarget.max_gpu())
        )
    except error:
        refusal = error.message()
    # Then: The stable snapshot refusal occurs before device execution.
    assert_equal(refusal, "invalid_forward_input_snapshot")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
