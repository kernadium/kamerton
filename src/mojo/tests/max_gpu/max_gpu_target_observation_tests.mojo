"""Actual one-owner observation after graph execution; no second-context join."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
    max_gpu_device_identity,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelLossInput,
)
from kamerton_mojo.runner.device.target_observation import (
    observe_private_max_gpu_target,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload


def test_should_retain_actual_tuple_when_observation_uses_same_explicit_max_execution_owner() raises:
    # Given: One explicitly selected HIP device-zero engine and real graph operands.
    var model = _model(output_width=3)
    var workload = _workload(2)
    var source = _initialize(model)
    var backend = MaxGpuComputeBackend[DType.float32](model, workload, 0, "hip")
    var gpu: ModelEngine[MaxGpuComputeBackend[DType.float32]]
    try:
        gpu = ModelEngine[MaxGpuComputeBackend[DType.float32]](
            backend^, source, workload
        )
    except error:
        raise Error(error.message())
    var inputs: List[Float32] = [
        Float32(0.5),
        Float32(-0.25),
        Float32(0.25),
        Float32(-0.5),
    ]
    var targets: List[Float32] = [
        Float32(0.1),
        Float32(-0.2),
        Float32(0.3),
        Float32(-0.1),
        Float32(0.2),
        Float32(-0.3),
    ]
    # When: That same owner executes forward and produces its retained target tuple.
    try:
        _ = gpu.execute_forward(
            inputs,
            "owner-observation",
            ModelLossInput.mse(targets^),
            ForwardOutputCapture.capture(),
        )
    except error:
        raise Error(error.message())
    var bytes: List[UInt8]
    try:
        bytes = observe_private_max_gpu_target(gpu, 0, "hip")
    except _:
        raise Error("unexpected_execution_owner_observation_refusal")
    var tuple = String(from_utf8=bytes)
    # Then: Tuple and context identities agree; mismatched selection is refused.
    var identity = max_gpu_device_identity(gpu._backend)
    assert_equal(identity[0], "hip")
    assert_equal(identity[2], 0)
    assert_equal(tuple.find('["hip","0",') == 0, True)
    assert_equal(gpu.has_forward_cache(), True)
    print("Actual retained MAX execution-owner tuple:", tuple)
    for wrong_id in [1, -1]:
        var refused = False
        try:
            _ = observe_private_max_gpu_target(gpu, wrong_id, "hip")
        except _:
            refused = True
        assert_equal(refused, True)
    var refused = False
    try:
        _ = observe_private_max_gpu_target(gpu, 0, "cuda")
    except _:
        refused = True
    assert_equal(refused, True)


def test_should_refuse_before_owner_allocation_when_explicit_max_selection_is_unsupported() raises:
    # Given: An authenticated model/workload and unsupported API or negative device selections.
    var model = _model(output_width=3)
    var workload = _workload(2)
    # When: MaxGpuComputeBackend receives each unsupported explicit selection.
    for api in ["cuda", ""]:
        var refusal = String("not_refused")
        try:
            _ = MaxGpuComputeBackend[DType.float32](model, workload, 0, api)
        except error:
            refusal = String(error)
        # Then: Every selection is refused without manufacturing an execution owner.
        assert_equal(refusal, "max_gpu_backend:unsupported_device")
    var refused = False
    try:
        _ = MaxGpuComputeBackend[DType.float32](model, workload, -1, "hip")
    except _:
        refused = True
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
