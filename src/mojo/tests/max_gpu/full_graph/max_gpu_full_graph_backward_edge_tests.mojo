"""Physical failure-atomicity edges for resident GRAPH-001 reverse."""

from std.collections import List, Optional
from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelLossInput,
)
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.tensor_view_support import _contiguous, _data_type


def _apply_overflow_parameter_values(
    mut storage_bits: List[UInt64],
    canonical_name: String,
    bfloat16_backward: Bool,
):
    if bfloat16_backward:
        var replacement = UInt64(0)
        if canonical_name == "input_projection.weight":
            replacement = UInt64(0x3F800000)
        elif canonical_name == "output_projection.weight":
            replacement = UInt64(0x7F7F0000)
        elif canonical_name == "output_projection.bias":
            replacement = UInt64(0xFF7F0000)
        elif (
            canonical_name == "blocks.00000000.normalization_scale"
            or canonical_name == "final_normalization.normalization_scale"
        ):
            replacement = UInt64(0x3F800000)
        for element_index in range(len(storage_bits)):
            storage_bits[element_index] = replacement
    elif canonical_name == "output_projection.weight":
        # contract: largest finite fp32 only overflows the reverse product.
        storage_bits[0] = UInt64(0x7F7FFFFF)


def _late_overflow_engine[
    dtype: DType
](bfloat16_backward: Bool = False) raises -> ModelEngine[
    MaxGpuComputeBackend[dtype]
]:
    var model = _model(
        output_bias=bfloat16_backward,
        block_count=1,
        input_width=1,
        model_width=1,
        intermediate_width=1,
        output_width=1,
    )
    var source = _initialize(model=model, parameter_seed=UInt64(0x123))
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_gpu_plan_refusal:" + error.identifier())
    var entries = List[ParameterRegistryEntry](
        capacity=Int(plan.descriptor_count())
    )
    for parameter_index in range(Int(plan.descriptor_count())):
        var logical_index = UInt64(parameter_index)
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
        except error:
            raise Error(
                "unexpected_gpu_descriptor_refusal:" + error.identifier()
            )
        var storage_bits: List[UInt64]
        try:
            storage_bits = source.parameter_storage_bits_at(logical_index)
        except error:
            raise Error(
                "unexpected_gpu_parameter_refusal:" + error.identifier()
            )
        var canonical_name = descriptor.canonical_name()
        _apply_overflow_parameter_values(
            storage_bits, canonical_name, bfloat16_backward
        )
        var shape: TensorShape
        try:
            shape = descriptor.shape()
        except error:
            raise Error("unexpected_gpu_shape_refusal:" + error.identifier())
        var view = _contiguous(
            storage_bits^, shape.dimensions(), _data_type("fp32")
        )
        try:
            entries.append(ParameterRegistryEntry(descriptor^, view^))
        except _:
            raise Error("unexpected_gpu_entry_refusal")
    var registry: ParameterRegistry
    try:
        registry = ParameterRegistry(entries^)
    except _:
        raise Error("unexpected_gpu_registry_refusal")
    var candidate = InitializedEngine(
        model_configuration=model,
        initialization_input=Optional(
            AuthenticatedInitializationInput(parameter_seed=UInt64(0x123))
        ),
        parameter_registry=registry^,
    )
    return _gpu_engine[dtype](
        source=candidate, workload=_workload(batch_size=1)
    )


def _backward_refused[
    dtype: DType
](
    mut engine: ModelEngine[MaxGpuComputeBackend[dtype]],
    batch_identity: String,
) -> Bool:
    try:
        _ = engine.execute_backward(batch_identity)
    except _:
        return True
    return False


def test_should_publish_nothing_when_late_reverse_overflows() raises:
    # Given: Zero activations keep a maximum finite output weight forward-safe.
    var engine = _late_overflow_engine[DType.float32]()
    _ = engine.execute_forward(
        [Float32(0.0)],
        "gpu-late-backward",
        ModelLossInput.mse([Float32(1.0)]),
        ForwardOutputCapture.capture(),
    )
    # When: The loss derivative times that weight overflows after cache take.
    var numerical_refusal = _backward_refused(engine, "gpu-late-backward")
    var replay_refusal = _backward_refused(engine, "gpu-late-backward")
    # Then: No partial result or one-shot authority survives the late failure.
    assert_equal(numerical_refusal, True)
    assert_equal(replay_refusal, True)
    assert_equal(engine.has_forward_cache(), False)


def test_should_consume_bfloat16_cache_when_late_reverse_overflows() raises:
    # Given: A finite cancelling bf16 head whose reverse product overflows.
    var engine = _late_overflow_engine[DType.bfloat16](bfloat16_backward=True)
    _ = engine.execute_forward(
        [Float32(1.0)],
        "gpu-bf16-late-backward",
        ModelLossInput.mse([Float32(1.0)]),
        ForwardOutputCapture.capture(),
    )
    assert_equal(engine.has_forward_cache(), True)
    # When: The cached head gradient multiplies maximum finite bf16 weight.
    var numerical_refusal = _backward_refused(engine, "gpu-bf16-late-backward")
    var replay_refusal = _backward_refused(engine, "gpu-bf16-late-backward")
    # Then: No result or consumed one-shot cache survives the late refusal.
    assert_equal(numerical_refusal, True)
    assert_equal(replay_refusal, True)
    assert_equal(engine.has_forward_cache(), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
