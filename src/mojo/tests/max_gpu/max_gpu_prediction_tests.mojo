"""Authenticated bare-parameter null-loss MAX forwards, without fake workloads."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import LossIdentity, WorkloadConfiguration
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelForwardResult,
    ModelLossInput,
)
from kamerton_mojo.engine.state import capture_parameters
from tests.engine.engine_state_dump_tests import _dump
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _workload,
)
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _gpu_engine,
    _input_values,
    _mse_target_values,
)


def _assert_configured_loss_prediction_paths[
    dtype: DType
](bare: InitializedEngine, actual: ModelForwardResult) raises:
    # Preserve configured-loss behavior and truthful readbacks on both finish paths.
    var loss_gpu = _gpu_engine[dtype](bare, _workload(2))
    var with_loss = loss_gpu.execute_forward(
        _input_values(),
        "loss-forward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    assert_equal(with_loss.output_bits, actual.output_bits)
    assert_equal(len(with_loss.loss_bits), 1)
    assert_equal(loss_gpu.has_forward_cache(), True)
    var resident_gpu = _gpu_engine[dtype](bare, _workload(2))
    var resident = resident_gpu.execute_forward(
        _input_values(),
        "resident-forward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.omit(),
    )
    assert_equal(len(resident.output_bits), 0)
    assert_equal(resident.loss_bits, with_loss.loss_bits)


def _exercise[dtype: DType](mode: String) raises:
    var model = _model(output_width=3, block_count=2)
    var initialized = _initialize(model, 0x123)
    var saved = _dump(initialized)
    var bare: InitializedEngine
    try:
        bare = capture_parameters(
            model,
            saved.bytes(),
            UInt64(len(saved.bytes())),
            saved.artifact().sha256(),
        )
    except _:
        raise Error("prediction_parameters_refused")
    var workload: WorkloadConfiguration
    try:
        workload = WorkloadConfiguration(2, Optional[LossIdentity]())
    except _:
        raise Error("prediction_workload_refused")
    var cpu = _cpu_engine[dtype](initialized, workload)
    var expected = cpu.execute_forward(
        _input_values(),
        "prediction-reference",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    var gpu = _gpu_engine[dtype](bare, workload)
    var generation = gpu.parameter_generation_id()
    var actual = gpu.execute_forward(
        _input_values(),
        "prediction-only",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    # Bitwise repeatability is self-route, not CPU/GPU instruction identity.
    assert_equal(len(actual.output_bits), len(expected.output_bits))
    print(
        "MAX_GPU_PREDICTION_DIAGNOSTIC accuracy=NoEvidence mode=",
        mode,
        " gpu_bits=",
        actual.output_bits,
        " cpu_bits=",
        expected.output_bits,
        sep="",
    )
    assert_equal(actual.parameter_generation_id, generation)
    assert_equal(actual.storage_dtype, mode)
    assert_equal(len(actual.loss_bits), 0)
    assert_equal(actual.loss_identity, "")
    assert_equal(gpu.has_parameter_seed(), False)
    var repeated_gpu = _gpu_engine[dtype](bare, workload)
    var repeated = repeated_gpu.execute_forward(
        _input_values(),
        "prediction-repeated",
        ModelLossInput.none(),
        ForwardOutputCapture.capture(),
    )
    assert_equal(repeated.output_bits, actual.output_bits)
    var refused = False
    try:
        _ = gpu.execute_backward("prediction-only")
    except _:
        refused = True
    assert_equal(refused, True)
    _assert_configured_loss_prediction_paths[dtype](bare, actual)


def test_should_execute_authenticated_prediction_without_target_loss_or_reverse_cache_when_mode_is_fp32() raises:
    # Given: A bare authenticated parameter source and the fp32 prediction route.
    # When: Fresh, repeated, configured-loss and resident finish paths execute.
    _exercise[DType.float32]("fp32")
    # Then: Self-route outputs repeat exactly; reverse authority remains refused.


def test_should_execute_authenticated_prediction_without_target_loss_or_reverse_cache_when_mode_is_bf16() raises:
    # Given: A bare authenticated parameter source and the bf16 prediction route.
    # When: Fresh, repeated, configured-loss and resident finish paths execute.
    _exercise[DType.bfloat16]("bf16")
    # Then: Self-route outputs repeat exactly; reverse authority remains refused.


def test_should_refuse_before_prediction_execution_when_configured_loss_is_omitted() raises:
    # Given: A physical graph whose workload requires a configured loss.
    var source = _initialize(_model(output_width=3))
    var gpu = _gpu_engine[DType.float32](source, _workload(2))
    var refusal = String("not_refused")
    # When: Prediction-only execution is attempted without its required target.
    try:
        _ = gpu.execute_forward(
            _input_values(),
            "loss-required",
            ModelLossInput.none(),
            ForwardOutputCapture.capture(),
        )
    except error:
        refusal = error.message()
    # Then: Admission refuses before a forward cache can be published.
    assert_equal(refusal, "model_engine:prediction_only_requires_null_loss")
    assert_equal(gpu.has_forward_cache(), False)


def test_should_observe_runtime_api_and_ordinal_without_claiming_stable_physical_identity_when_hip_contexts_are_selected() raises:
    # Given: Two actual contexts on the selected HIP device.
    var selected = open_max_gpu_device_context(device_id=0, api="hip")
    var separate = open_max_gpu_device_context(device_id=0, api="hip")
    # When: The executing pinned runtime's API, ID and name are read directly.
    assert_equal(selected.id(), 0)
    assert_equal(selected.api(), "hip")
    assert_equal(selected.name(), separate.name())
    assert_equal(selected.id(), separate.id())
    # Then: Labels identify this runtime device, not a stable hardware UUID or context.
    assert_equal(selected.name().byte_length() > 0, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
