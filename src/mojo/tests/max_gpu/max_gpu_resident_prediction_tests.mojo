"""Physical resident-owner reuse and final sequence outputs; not qualification."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelForwardResult,
    ModelLossInput,
)
from kamerton_mojo.engine.model_prediction import ModelPredictionOwner
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import (
    _admit_authenticated_forward,
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.runner.forward.forward_sequence_execution import (
    require_forward_sequence_total,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.engine.resident_prediction_tests import _prediction_workload
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.ordinary.ordinary_forward_tests import _inputs, _payload, _request
from tests.runner.runner_dispatch_test_support import _parse


def _gpu_execution(
    dtype: String,
    backend_id: String = "gpu_max",
    provider_id: String = "project_owned_max",
    device_id: String = "hip_gpu0",
) raises -> ExecutionConfiguration:
    return _execution(
        dtype,
        backend_id=backend_id,
        provider_id=provider_id,
        configuration_id="mojo_gpu_max_" + dtype,
        target_id="gpu",
        device_id=device_id,
    )


def _owner[
    dtype: DType
](
    source: InitializedEngine,
    workload: WorkloadConfiguration,
) raises -> ModelPredictionOwner[MaxGpuComputeBackend[dtype]]:
    var backend = MaxGpuComputeBackend[dtype](
        source.model_configuration(), workload, 0, "hip"
    )
    try:
        return ModelPredictionOwner(backend^, source, workload)
    except error:
        raise Error("resident_gpu_owner_refused:" + error.message())


def _owner[
    dtype: DType
](source: InitializedEngine) raises -> ModelPredictionOwner[
    MaxGpuComputeBackend[dtype]
]:
    return _owner[dtype](source, _prediction_workload())


def _predict[
    dtype: DType
](
    mut owner: ModelPredictionOwner[MaxGpuComputeBackend[dtype]],
    values: List[Float32],
    identity: String,
) raises -> List[UInt64]:
    try:
        return owner.predict_bits(values, identity)
    except error:
        raise Error("resident_gpu_prediction_refused:" + error.message())


def _ordinary[
    dtype: DType
](source: InitializedEngine, values: List[Float32]) raises -> List[UInt64]:
    var engine = _gpu_engine[dtype](source, _workload())
    try:
        return engine.execute_forward(
            values,
            "ordinary",
            ModelLossInput.mse([Float32(0)]),
            ForwardOutputCapture.capture(),
        ).output_bits.copy()
    except error:
        raise Error("ordinary_gpu_prediction_refused:" + error.message())


def _prepare(
    request: EngineRequest, inputs: List[RunnerInputPayload], selected: Bool
) raises -> PreparedGraphArtifacts:
    var selection = Optional(
        PrivateMaxGpuDeviceSelection(0, "hip", True, False)
    ) if selected else Optional[PrivateMaxGpuDeviceSelection]()
    try:
        return prepare_forward_artifacts(
            request,
            inputs,
            target=Optional(ExecutionTarget.max_gpu(selection)),
        )
    except error:
        raise Error("ordinary_gpu_adapter_refused:" + error.message())


def _exercise_owner[dtype: DType](dtype_name: String) raises:
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var owner = _owner[dtype](source)
    for ordinal in range(6):
        var values: List[Float32] = [
            Float32(2.0) if ordinal % 2 == 0 else Float32(-0.5)
        ]
        var expected = _ordinary[dtype](source, values)
        var actual = _predict(owner, values, "resident-" + String(ordinal))
        assert_equal(actual, expected, dtype_name)
        assert_equal(
            owner.completed_forward_count(), UInt64(ordinal + 1), dtype_name
        )
        assert_equal(owner.compute_preparation_count(), UInt64(1), dtype_name)


def test_should_reuse_fp32_device_weights_when_public_owner_predicts_repeatedly() raises:
    # Given: A loaded model on the explicit MAX HIP device.
    # When: The public library owner runs six fresh alternating predictions.
    _exercise_owner[DType.float32]("fp32")
    # Then: Completed counts and exact same-route outputs agree without backward state.


def test_should_round_bf16_device_weights_once_when_public_owner_predicts_repeatedly() raises:
    # Given: Logical BF16 has real BF16 device compute buffers.
    # When: Six fresh predictions cycle through two distinct inputs.
    _exercise_owner[DType.bfloat16]("bf16")
    # Then: The same prepared buffers survive every completed pass, with one conversion.


def test_should_count_no_prediction_when_device_input_shape_is_invalid() raises:
    # Given: A valid BF16 owner and a wrong-width request.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var owner = _owner[DType.bfloat16](source)
    var refused = False
    # When: Engine admission rejects the values before graph execution.
    try:
        _ = owner.predict_bits([Float32(1.0), Float32(2.0)], "wrong-shape")
    except _:
        refused = True
    # Then: No completed work or spurious preparation is reported.
    assert_equal(refused, True)
    assert_equal(owner.completed_forward_count(), UInt64(0))
    assert_equal(owner.compute_preparation_count(), UInt64(1))


def test_should_preserve_prepared_device_values_when_prediction_cache_is_exported() raises:
    # Given: A loaded BF16 engine and prediction owner with unchanged weights.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var engine = _gpu_engine[DType.bfloat16](source, _prediction_workload())
    var owner = _owner[DType.bfloat16](source)
    var execution = _gpu_execution("bf16")
    # When: ModelEngine executes forward and exports its cache twice.
    var cached = engine.execute_forward(
        [Float32(2)],
        "cached",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    var cache_bytes = engine.export_activation_cache(execution)
    var repeated_bytes = engine.export_activation_cache(execution)
    var actual = _predict(owner, [Float32(2)], "after-cache")
    # Then: Cache publication repeats identically and matches prediction owner bits.
    assert_equal(len(cache_bytes) > 0, True)
    assert_equal(repeated_bytes, cache_bytes)
    assert_equal(actual, cached.output_bits)
    assert_equal(owner.compute_preparation_count(), UInt64(1))


def test_should_preserve_prepared_device_values_when_backward_does_not_update_weights() raises:
    # Given: A loaded BF16 training graph with one retained forward.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var engine = _gpu_engine[DType.bfloat16](source, _workload())
    # When: Backward completes without applying an optimizer update, then forward repeats.
    var first = engine.execute_forward(
        [Float32(2)],
        "before",
        ModelLossInput.mse([Float32(0)]),
        ForwardOutputCapture.capture(),
    )
    _ = engine.execute_backward("before")
    var second = engine.execute_forward(
        [Float32(2)],
        "after",
        ModelLossInput.mse([Float32(0)]),
        ForwardOutputCapture.capture(),
    )
    # Then: Unchanged masters produce identical outputs across both operations.
    assert_equal(first.output_bits, second.output_bits)


def _gpu_sequence_request(
    dtype: String, inputs: List[RunnerInputPayload]
) raises -> EngineRequest:
    var request = _request(False, dtype, inputs)
    var configuration = _parse_configuration(request)
    configuration._execution = _gpu_execution(dtype)
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
    except _:
        raise Error("gpu_forward_fixture_encoding_refused")
    try:
        var parser = _JsonParser(bytes)
        request._configuration = RunnerJsonValue(parser.parse())
    except _:
        raise Error("gpu_forward_fixture_encoding_refused")
    request._requested_execution._route._backend_id = "gpu_max"
    request._requested_execution._route._provider_id = "project_owned_max"
    request._requested_execution._route._configuration_id = (
        "mojo_gpu_max_" + dtype
    )
    request._requested_execution._route._target_id = "gpu"
    request._requested_execution._route._device_id = "hip_gpu0"
    request._request_id = String("g") * 128
    var canonical_request: List[UInt8]
    try:
        canonical_request = _canonical_request_bytes(request)
    except _:
        raise Error("gpu_forward_fixture_request_refused")
    return _parse(String(from_utf8=canonical_request))


def _exercise_sequence(dtype: String, count: Int = 4) raises:
    var inputs = _sequence_inputs(
        '{"forward_count":'
        + String(count)
        + ',"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var authenticated = _gpu_sequence_request(dtype, inputs)
    var actual = _prepare(authenticated, inputs, True).outputs()
    var ordinary = _inputs(False)
    var first = _prepare(
        _request(False, dtype, ordinary), ordinary, False
    ).outputs()
    ordinary[1] = _payload("input", inputs[2].bytes())
    var expected = _prepare(
        _request(False, dtype, ordinary), ordinary, False
    ).outputs()
    assert_equal(len(actual), 1)
    assert_equal(first[0].bytes() != expected[0].bytes(), True)
    assert_equal(
        actual[0].bytes(),
        first[0].bytes() if count % 2 == 1 else expected[0].bytes(),
    )


def _parse_configuration(request: EngineRequest) raises -> ConfigurationRecord:
    try:
        return _admit_configuration(request)
    except error:
        raise Error(
            "gpu_forward_fixture_configuration_refused:" + error.identifier()
        )


def test_should_publish_final_device_output_when_forward_sequence_cycles() raises:
    # Given: Four forwards over two distinct inputs, ending on input one in each format.
    # When: The ordinary GPU adapter loads one public engine owner per request.
    for dtype in [String("fp32"), "bf16"]:
        _exercise_sequence(dtype)
    # Then: The final completed output equals the same-route ordinary final input.


def test_should_execute_device_count_bounds_when_even_and_odd_sequences_complete() raises:
    # Given: K=2 with N=K, oddN=5 and actual N=4096, plus a 128-byte request ID.
    # When: The shared ordinary adapter executes all native projection witnesses.
    for count in [2, 5, 4096]:
        _exercise_sequence("bf16", count)
    # Then: Native totals prove N even when oddN's final input also matches N=1/3.


def test_should_refuse_short_odd_sequence_when_real_device_work_matches_only_three_of_five_passes() raises:
    # Given: Authenticated GPU N=5 and real passes with the same N=3/N=5 tail output.
    var inputs = _sequence_inputs(
        '{"forward_count":5,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    var request = _gpu_sequence_request("bf16", inputs)
    var admission: ForwardAdmission
    try:
        admission = _admit_authenticated_forward(request, inputs)
    except _:
        raise Error("short_sequence_admission_refused")
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var owner = _owner[DType.bfloat16](source)
    var before = owner.completed_projection_count()
    var final = _predict(owner, [Float32(2)], "short-0")
    for ordinal in range(1, 3):
        final = _predict(
            owner,
            [Float32(2) if ordinal % 2 == 0 else Float32(-0.5)],
            "short-" + String(ordinal),
        )
    var ordinary = _ordinary[DType.bfloat16](source, [Float32(2)])
    assert_equal(final, ordinary)
    var actual = owner.completed_projection_count()
    var refused = False
    # When: The production total checker requires authenticated N=5's native work.
    try:
        require_forward_sequence_total(
            actual,
            before,
            admission.sequence_count,
            Int(admission.configuration.model_configuration().block_count()),
        )
    except error:
        refused = (
            error.exit_code() == 1
            and error.message() == "forward_sequence_total_native_work_mismatch"
        )
    # Then: Output agreement and successful owner counts cannot hide two missing passes.
    assert_equal(refused, True)
    assert_equal(actual - before, UInt64(15))  # derived:3passes*(2+3*oneblock).
    assert_equal(owner.completed_forward_count(), UInt64(3))


def test_should_refuse_foreign_route_when_public_gpu_owner_would_substitute_execution() raises:
    # Given: Otherwise valid tuples with one foreign backend, provider or device.
    for case_id in [String("backend"), "provider", "device"]:
        var request = _gpu_sequence_request(
            "bf16",
            _sequence_inputs(
                '{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}'
            ),
        )
        if case_id == "backend":
            request._requested_execution._route._backend_id = "cpu_scalar"
        elif case_id == "provider":
            request._requested_execution._route._provider_id = (
                "foreign_provider"
            )
        else:
            request._requested_execution._route._device_id = "foreign_device"
        var refused = False
        # When: The forward runner admits the foreign route against MAX GPU target.
        try:
            ExecutionTarget.max_gpu(
                Optional(PrivateMaxGpuDeviceSelection(0, "hip", True, False))
            ).admit_route(request)
        except error:
            refused = error.is_unimplemented()
        # Then: It rejects before opening a context rather than executing another route.
        assert_equal(refused, True, case_id)


def _exercise_reused_scratch[
    dtype: DType
](
    source: InitializedEngine,
    workload: WorkloadConfiguration,
    first_input: List[Float32],
    second_input: List[Float32],
    dtype_name: String,
) raises:
    var owner = _owner[dtype](source, workload)
    var first_ref = _gpu_engine[dtype](source, workload)
    var second_ref = _gpu_engine[dtype](source, workload)
    var first_reused = _predict(owner, first_input, "step-0")
    var second_reused = _predict(owner, second_input, "step-1")
    var first_expected = first_ref.execute_forward(
        first_input,
        "step-0",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    var second_expected = second_ref.execute_forward(
        second_input,
        "step-1",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    assert_equal(first_reused, first_expected.output_bits, dtype_name)
    assert_equal(second_reused, second_expected.output_bits, dtype_name)
    assert_equal(owner.completed_forward_count(), UInt64(2), dtype_name)
    assert_equal(owner.compute_preparation_count(), UInt64(1), dtype_name)


def test_should_match_standalone_graph_bits_when_predicting_repeatedly_with_reused_scratch() raises:
    # Given: Multi-block FP32 and BF16 resident prediction owners exercising odd/even
    # ping-pong residual buffers and distinct consecutive inputs.
    var model = _model(
        input_width=2,
        model_width=3,
        intermediate_width=4,
        block_count=2,
        output_width=2,
        output_bias=True,
    )
    var source = _initialize(model)
    var workload: WorkloadConfiguration
    try:
        workload = WorkloadConfiguration(Int64(2), Optional[LossIdentity]())
    except error:
        raise Error("reused_scratch_workload_failed:" + error.identifier())
    var first_input: List[Float32] = [
        Float32(0.5),
        Float32(-1.25),
        Float32(2.0),
        Float32(-0.5),
    ]
    var second_input: List[Float32] = [
        Float32(-1.5),
        Float32(0.75),
        Float32(0.25),
        Float32(1.5),
    ]
    # When: Predicting step-0 and step-1 on resident owners and standalone engines.
    _exercise_reused_scratch[DType.float32](
        source, workload, first_input, second_input, "fp32"
    )
    _exercise_reused_scratch[DType.bfloat16](
        source, workload, first_input, second_input, "bf16"
    )
    # Then: Reusable device/host buffers match standalone allocation output bits.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
