"""Resident graph inventories, fixed round-in KAT and same-route assertions.

Repeat checks do not establish independent numerical accuracy (NoEvidence).
"""

from std.collections import Optional
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
    max_gpu_device_identity,
)
from kamerton_mojo.engine.model_engine import (
    ModelEngine,
    ModelForwardResult,
)
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from kamerton_mojo.kernels.core.forward_kernels import round_fp32_to_bf16_bits
from tests.graph.graph_forward_support import _initialize
from tests.tensor_view_support import _assert_bits, _bf16_bits_u16, _data_type


def _input_values() -> List[Float32]:
    return [0.25, -0.5, 0.75, 0.125]


def _mse_target_values() -> List[Float32]:
    return [0, 0.25, -0.5, 0.125, -0.75, 1]


def _gpu_engine[
    dtype: DType
](
    source: InitializedEngine, workload: WorkloadConfiguration
) raises -> ModelEngine[MaxGpuComputeBackend[dtype]]:
    var backend = MaxGpuComputeBackend[dtype](
        source.model_configuration(), workload, 0, "hip"
    )
    try:
        return ModelEngine[MaxGpuComputeBackend[dtype]](
            backend^, source, workload
        )
    except error:
        raise Error(error.message())


def _rebuilt_parameter_entry(
    original: InitializedEngine,
    plan: ParameterShapePlan,
    source_index: Int,
    replace_second_block_scale: Bool,
    fp32: ElementDataType,
) raises -> ParameterRegistryEntry:
    var descriptor: ParameterShapeDescriptor
    var shape: TensorShape
    var storage: List[UInt64]
    try:
        descriptor = plan.descriptor_at(Int64(source_index))
    except _:
        raise Error("unexpected_rebuilt_descriptor_refusal")
    try:
        shape = descriptor.shape()
    except _:
        raise Error("unexpected_rebuilt_shape_refusal")
    try:
        storage = original.parameter_storage_bits_at(UInt64(source_index))
    except _:
        raise Error("unexpected_rebuilt_source_refusal")
    if (
        replace_second_block_scale
        and descriptor.canonical_name() == "blocks.00000001.normalization_scale"
    ):
        storage[0] = UInt64(0x3F808001)
        storage[1] = UInt64(0xBF808001)
    var view: TensorView
    try:
        view = TensorView.contiguous(storage^, shape.dimensions(), fp32)
    except _:
        raise Error("unexpected_rebuilt_view_refusal")
    var entry: ParameterRegistryEntry
    try:
        entry = ParameterRegistryEntry(descriptor^, view^)
    except _:
        raise Error("unexpected_rebuilt_entry_refusal")
    return entry^


def _rebuilt_source(
    model: ModelConfiguration,
    reorder_first_two: Bool,
    replace_second_block_scale: Bool,
) raises -> InitializedEngine:
    var original = _initialize(model, UInt64(0x123))
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("unexpected_rebuilt_plan_refusal")
    var entries = List[ParameterRegistryEntry](
        capacity=Int(plan.descriptor_count())
    )
    var fp32 = _data_type("fp32")
    for parameter_index in range(Int(plan.descriptor_count())):
        var source_index = parameter_index
        if reorder_first_two and parameter_index == 0:
            source_index = 1
        elif reorder_first_two and parameter_index == 1:
            source_index = 0
        var entry = _rebuilt_parameter_entry(
            original, plan, source_index, replace_second_block_scale, fp32
        )
        entries.append(entry^)
    var registry: ParameterRegistry
    try:
        registry = ParameterRegistry(entries^)
    except _:
        raise Error("unexpected_rebuilt_registry_refusal")
    return InitializedEngine(
        model,
        Optional(AuthenticatedInitializationInput(UInt64(0x123))),
        registry^,
    )


def _reordered_source(model: ModelConfiguration) raises -> InitializedEngine:
    return _rebuilt_source(model, True, False)


def _bfloat16_scale_source(
    model: ModelConfiguration,
) raises -> InitializedEngine:
    return _rebuilt_source(model, False, True)


def _assert_physical_result[
    dtype: DType
](
    engine: ModelEngine[MaxGpuComputeBackend[dtype]],
    result: ModelForwardResult,
    replica: ModelForwardResult,
) raises:
    _assert_bits(result.output_bits, replica.output_bits)
    _assert_bits(result.loss_bits, replica.loss_bits)
    assert_equal(len(result.output_bits), 6)
    assert_equal(len(result.loss_bits), 1)
    var identity = max_gpu_device_identity(engine._backend)
    assert_equal(identity[0], "hip")
    assert_equal(identity[1].byte_length() > 0, True)


def _bfloat16_bits(values: List[UInt64]) -> List[UInt16]:
    return _bf16_bits_u16(values)


def _boundary_residual_bits() -> List[UInt16]:
    return _bfloat16_bits(
        [
            UInt64(0x3F80),
            UInt64(0x3F00),
            UInt64(0xBF40),
            UInt64(0x3E80),
        ]
    )


def _boundary_projection_bits() -> List[UInt16]:
    return _bfloat16_bits(
        [
            UInt64(0x3E80),
            UInt64(0xBE80),
            UInt64(0x3F00),
            UInt64(0x3E00),
        ]
    )


def _assert_bfloat16_scale_round_in(
    source: InitializedEngine,
) raises:
    # This literal conversion KAT is not a peer-route graph correctness gate.
    var scale_master_bits: List[UInt64]
    try:
        scale_master_bits = source.find_parameter_storage_bits(
            "blocks.00000001.normalization_scale"
        )
    except _:
        raise Error("unexpected_scale_master_refusal")
    var rounded = List[UInt64](capacity=len(scale_master_bits))
    for word in scale_master_bits:
        rounded.append(
            UInt64(
                round_fp32_to_bf16_bits(bitcast[DType.float32](UInt32(word)))
            )
        )
    _assert_bits(rounded, [UInt64(0x3F81), UInt64(0xBF81)])
