"""Native ordinary output and loss preparation, without toy arithmetic or ambient state."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    LossIdentity,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.forward.forward_preparation import prepare_forward
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.engine.engine_state_dump_tests import _dump
from tests.engine.engine_state_load_support import _state_bytes
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _prediction_workload,
    _workload,
)
from tests.ordinary.ordinary_initialization_tests import _init_request
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_tensor_artifacts_tests import _encode


def _configuration(loss: Bool, dtype: String) raises -> ConfigurationRecord:
    var model = _model(
        input_width=1, model_width=1, intermediate_width=1, output_width=1
    )
    var workload = _workload()
    if not loss:
        try:
            workload = WorkloadConfiguration(1, Optional[LossIdentity]())
        except _:
            raise Error("unexpected_output_only_workload_refusal")
    var execution = _execution(dtype)
    try:
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            workload,
            Optional[OptimizerConfiguration](),
            execution^,
        )
    except _:
        raise Error("unexpected_forward_configuration_refusal")


def _payload(role: String, bytes: List[UInt8]) raises -> RunnerInputPayload:
    var reference = ArtifactReference(
        role,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        role + ".stpk",
        String(len(bytes)),
        _hash(bytes),
    )
    return RunnerInputPayload(reference, bytes.copy())


def _inputs(loss: Bool) raises -> List[RunnerInputPayload]:
    var engine = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var input = _contiguous(
        _fp32_bits([2]), [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    var inputs = List[RunnerInputPayload]()
    inputs.append(_payload("parameters", _dump(engine).bytes()))
    inputs.append(_payload("input", _encode("input", input)))
    if loss:
        var target = _contiguous(
            _fp32_bits([0]), [UInt64(1), UInt64(1)], _data_type("fp32")
        )
        inputs.append(_payload("target", _encode("target", target)))
    return inputs^


def _request(
    loss: Bool, dtype: String, inputs: List[RunnerInputPayload]
) raises -> EngineRequest:
    var request = _parse(_init_request(False))
    var configuration = _configuration(loss, dtype)
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
    except _:
        raise Error("unexpected_forward_configuration_encoding_refusal")
    try:
        var parser = _JsonParser(bytes)
        request._configuration = RunnerJsonValue(parser.parse())
    except _:
        raise Error("unexpected_forward_configuration_parsing_refusal")
    request._verb = "forward"
    request._request_id = "ordinary-forward-test"
    request._requested_execution._compute_dtype = dtype
    request._requested_execution._storage_dtype = dtype
    request._inputs = List[ArtifactReference]()
    for index in range(len(inputs)):
        request._inputs.append(inputs[index].reference())
    request._expected_outputs = List[OutputDeclaration]()
    if loss:
        request._expected_outputs.append(
            OutputDeclaration(
                "loss",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "loss.stpk",
            )
        )
    request._expected_outputs.append(
        OutputDeclaration(
            "output",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "output.stpk",
        )
    )
    var source: List[UInt8]
    try:
        source = _canonical_request_bytes(request)
    except _:
        raise Error("unexpected_forward_request_encoding_refusal")
    return _parse(String(from_utf8=source))


def _prepared(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> List[RunnerOutputPayload]:
    try:
        return prepare_forward(request, inputs)
    except error:
        raise Error("unexpected_forward_preparation_refusal:" + error.message())


def test_should_prepare_fp32_output_when_parameter_and_input_bytes_are_explicit() raises:
    # Given: A current output-only ordinary request with exact authenticated native TensorPacks.
    var inputs = _inputs(False)
    var request = _request(False, "fp32", inputs)
    # When: The real native graph runs without retaining backward state.
    var outputs = _prepared(request, inputs)
    # Then: One TensorPack output preserves the existing independently pinned GRAPH-001 KAT words.
    var expected = _contiguous(
        [UInt64(0xBF7AC21D)], [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    assert_equal(len(outputs), 1)
    assert_equal(outputs[0].declaration().name(), "output")
    assert_equal(outputs[0].bytes(), _encode("output", expected))


def test_should_avoid_extra_serialization_rounding_when_output_route_is_bf16() raises:
    # Given: Explicit FP32 source artifacts and a closed BF16 execution configuration.
    var inputs = _inputs(False)
    var request = _request(False, "bf16", inputs)
    var engine = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var runtime = _cpu_engine[DType.bfloat16](engine, _prediction_workload())
    var expected = runtime.execute_forward(
        [Float32(2.0)], "independent", ModelLossInput.none()
    )
    # When: Ordinary preparation uses the same existing native BF16 graph path.
    var outputs = _prepared(request, inputs)
    var expected_view = _contiguous(
        expected.output_bits.copy(),
        [UInt64(1), UInt64(1)],
        _data_type("bf16"),
    )
    # Then: TensorPack packaging preserves the actual stored BF16 bits exactly.
    assert_equal(outputs[0].bytes(), _encode("output", expected_view))


def test_should_prepare_loss_in_declared_order_when_target_is_explicit() raises:
    # Given: One explicit target and the current MSE configuration, with loss declared before output.
    var inputs = _inputs(True)
    var request = _request(True, "fp32", inputs)
    # When: Exactly one native forward and existing loss kernel execute privately.
    var outputs = _prepared(request, inputs)
    # Then: The output closure obeys declaration order and loss is one real FP32 scalar TensorPack.
    assert_equal(len(outputs), 2)
    assert_equal(outputs[0].declaration().name(), "loss")
    assert_equal(outputs[1].declaration().name(), "output")
    # Derived from the independently pinned prediction word BF7AC21D, one FP32 square and batch size one.
    var expected_loss = _contiguous(
        [UInt64(0x3F759FB4)], [], _data_type("fp32")
    )
    assert_equal(outputs[0].bytes(), _encode("loss", expected_loss))


def _refusal(request: EngineRequest, inputs: List[RunnerInputPayload]) -> Int32:
    try:
        _ = prepare_forward(request, inputs)
    except error:
        return error.exit_code()
    return -1


def test_should_preserve_current_failure_classes_when_forward_inputs_are_invalid() raises:
    # Given: Adjacent caller-shape, exact-byte authentication and admitted nonfinite-input mutations.
    var extra_target = _inputs(True)
    var invalid_shape = _request(False, "fp32", extra_target)
    var corrupt = _inputs(False)
    var authenticated = _request(False, "fp32", corrupt)
    corrupt[1]._bytes[0] ^= UInt8(1)
    var nonfinite = _inputs(False)
    var view = _contiguous(
        [UInt64(0x7F800000)], [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    nonfinite[1] = _payload("input", _encode("input", view))
    var nonfinite_request = _request(False, "fp32", nonfinite)
    # When: Each reaches its distinct current admission or numerical boundary.
    # Then: Exit two, four and three remain distinct; none is capability refusal.
    assert_equal(_refusal(invalid_shape, extra_target), Int32(2))
    assert_equal(_refusal(authenticated, corrupt), Int32(4))
    assert_equal(_refusal(nonfinite_request, nonfinite), Int32(3))


def test_should_classify_failure_as_numerical_when_authenticated_parameters_are_nonfinite() raises:
    # Given: Valid complete parameter bytes and inventory containing one explicit infinity.
    var inputs = _inputs(False)
    var engine = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    inputs[0] = _payload(
        "parameters", _state_bytes(engine, nonfinite_first_value=True)
    )
    var request = _request(False, "fp32", inputs)
    # When: Exact authentication succeeds, then native registry materialization checks finiteness.
    # Then: Nonfinite exit three survives the engine/runner boundary.
    assert_equal(_refusal(request, inputs), Int32(3))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
