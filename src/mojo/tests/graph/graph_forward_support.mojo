"""Typed host graph fixtures shared by CPU and MAX GPU model-engine tests."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    LossIdentity,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine import InitializedEngine, initialize
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits, _view


def _model(
    output_bias: Bool = True,
    output_width: Int64 = 2,
    block_count: Int64 = 1,
    input_width: Int64 = 2,
    model_width: Int64 = 2,
    intermediate_width: Int64 = 3,
) raises -> ModelConfiguration:
    try:
        return ModelConfiguration(
            input_width,
            model_width,
            intermediate_width,
            block_count,
            output_width,
            output_bias,
            0.000001,
        )
    except error:
        raise Error("unexpected_model_refusal:" + error.identifier())


def _workload(
    batch_size: Int64 = 1, loss_identifier: String = "mean_squared_error"
) raises -> WorkloadConfiguration:
    try:
        return WorkloadConfiguration(
            batch_size, LossIdentity.from_identifier(loss_identifier)
        )
    except error:
        raise Error("unexpected_workload_refusal:" + error.identifier())


def _prediction_workload(batch_size: Int64 = 1) raises -> WorkloadConfiguration:
    try:
        return WorkloadConfiguration(batch_size, Optional[LossIdentity]())
    except error:
        raise Error(
            "unexpected_prediction_fixture_refusal:" + error.identifier()
        )


def _initialize(
    model: ModelConfiguration, parameter_seed: UInt64 = 0
) raises -> InitializedEngine:
    try:
        return initialize(
            model, AuthenticatedInitializationInput(parameter_seed)
        )
    except error:
        raise Error("unexpected_initialization_refusal:" + error.identifier())


def _cpu_engine[
    dtype: DType
](
    source: InitializedEngine, workload: WorkloadConfiguration
) raises -> ModelEngine[CpuComputeBackend[dtype]]:
    try:
        var backend = CpuComputeBackend[dtype](
            source.model_configuration(), workload
        )
        return ModelEngine[CpuComputeBackend[dtype]](backend^, source, workload)
    except error:
        raise Error("unexpected_cpu_engine_refusal:" + error.message())


def _fp32_list(view: TensorView) raises -> List[Float32]:
    var count = Int(view.element_count())
    var out = List[Float32](capacity=count)
    try:
        for logical_index in range(count):
            var word = view.logical_bits(UInt64(logical_index))
            out.append(bitcast[DType.float32](UInt32(word)))
    except error:
        raise Error("unexpected_logical_bits_refusal:" + error.identifier())
    return out^


def _late_failure_engine() raises -> InitializedEngine:
    var model = _model(
        output_width=1,
        input_width=1,
        model_width=1,
        intermediate_width=1,
    )
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("unexpected_late_fixture_plan_refusal")
    var entries = List[ParameterRegistryEntry](
        capacity=Int(plan.descriptor_count())
    )
    var fp32 = _data_type("fp32")
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
        except _:
            raise Error("unexpected_late_fixture_descriptor_refusal")
        var value_bits = UInt64(0x3F800000)
        if (
            descriptor.canonical_name() == "output_projection.weight"
            or descriptor.canonical_name() == "output_projection.bias"
        ):
            value_bits = UInt64(0x7F7FFFFF)
        var shape: TensorShape
        try:
            shape = descriptor.shape()
        except _:
            raise Error("unexpected_late_fixture_shape_refusal")
        var storage = List[UInt64](capacity=Int(shape.checked_element_count()))
        for _ in range(Int(shape.checked_element_count())):
            storage.append(value_bits)
        var view: TensorView
        try:
            view = TensorView.contiguous(storage^, shape.dimensions(), fp32)
        except _:
            raise Error("unexpected_late_fixture_view_refusal")
        var entry: ParameterRegistryEntry
        try:
            entry = ParameterRegistryEntry(descriptor^, view^)
        except _:
            raise Error("unexpected_late_fixture_entry_refusal")
        entries.append(entry^)
    var registry: ParameterRegistry
    try:
        registry = ParameterRegistry(entries^)
    except _:
        raise Error("unexpected_late_fixture_registry_refusal")
    return InitializedEngine(
        model, AuthenticatedInitializationInput(0), registry^
    )


def _four_class_view(
    values: List[Float32], view_case: Int
) raises -> TensorView:
    var fp32 = _data_type("fp32")
    var logical = _fp32_bits(values)
    var sentinel = UInt64(0x7FC00001)
    if view_case == 0:
        return _contiguous(logical^, [UInt64(2), UInt64(2)], fp32)
    if view_case == 1:
        return _view(
            [logical[0], logical[2], logical[1], logical[3]],
            [UInt64(2), UInt64(2)],
            [UInt64(1), UInt64(2)],
            0,
            [UInt8(1), UInt8(0)],
            [UInt8(1), UInt8(0)],
            fp32,
        )
    if view_case == 2:
        return _view(
            [sentinel, logical[0], logical[1], logical[2], logical[3]],
            [UInt64(2), UInt64(2)],
            [UInt64(2), UInt64(1)],
            1,
            [UInt8(0), UInt8(1)],
            [UInt8(0), UInt8(1)],
            fp32,
        )
    return _view(
        [
            logical[0],
            sentinel,
            logical[1],
            sentinel,
            logical[2],
            sentinel,
            logical[3],
            sentinel,
        ],
        [UInt64(2), UInt64(2)],
        [UInt64(4), UInt64(2)],
        0,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        fp32,
    )


def _four_class_input(view_case: Int) raises -> TensorView:
    return _four_class_view([0.25, -0.5, 0.75, 0.125], view_case)
