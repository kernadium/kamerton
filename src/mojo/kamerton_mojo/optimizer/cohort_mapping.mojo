"""Sole host cohort mapping shared by scalar and typed device planning."""

from kamerton_mojo.configuration import (
    GraphParameterRole,
    ModelConfiguration,
    ParameterShapeDescriptor,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_factory import (
    _checked_add,
    _checked_multiply,
)


def _cohort_ordinal(
    model: ModelConfiguration,
    descriptor: ParameterShapeDescriptor,
    logical_index: UInt64,
) raises OptimizerStateError -> UInt64:
    var model_width = UInt64(model.model_width())
    var input_width = UInt64(model.input_width())
    var intermediate_width = UInt64(model.intermediate_width())
    var block_width = _checked_add(model_width, intermediate_width)
    var blocks_end = _checked_add(
        model_width,
        _checked_multiply(UInt64(model.block_count()), block_width),
    )
    var output_base = _checked_add(model_width, blocks_end)
    var role = descriptor.graph_role()
    if role == GraphParameterRole.input_projection_weight:
        return logical_index // input_width
    if role == GraphParameterRole.final_normalization_scale:
        return _checked_add(blocks_end, logical_index)
    if role == GraphParameterRole.output_projection_weight:
        return _checked_add(output_base, logical_index // model_width)
    if role == GraphParameterRole.output_projection_bias:
        return _checked_add(output_base, logical_index)
    var block_number: UInt64
    try:
        block_number = UInt64(descriptor.block_ordinal())
    except _:
        raise OptimizerStateError.parameter_plan_mismatch
    var block_base = _checked_add(
        model_width, _checked_multiply(block_number, block_width)
    )
    if role == GraphParameterRole.block_normalization_scale:
        return _checked_add(block_base, logical_index)
    var intermediate_base = _checked_add(block_base, model_width)
    if (
        role == GraphParameterRole.block_up_projection_weight
        or role == GraphParameterRole.block_gate_projection_weight
    ):
        return _checked_add(intermediate_base, logical_index // model_width)
    if role == GraphParameterRole.block_down_projection_weight:
        return _checked_add(
            intermediate_base, logical_index % intermediate_width
        )
    raise OptimizerStateError.parameter_plan_mismatch


@fieldwise_init
struct _DeviceCohortMapping(Equatable, ImplicitlyCopyable):
    """Resolved base ordinal, stride, and index mode for one parameter role."""

    var cohort_base: Int
    var cohort_stride: Int
    var cohort_mapping: Int


def _device_cohort_mapping(
    model: ModelConfiguration, descriptor: ParameterShapeDescriptor
) raises OptimizerStateError -> _DeviceCohortMapping:
    var base = _cohort_ordinal(model, descriptor, UInt64(0))
    if base > UInt64(Int32.MAX):
        raise OptimizerStateError.extent_unrepresentable
    var role = descriptor.graph_role()
    var stride = Int(1)
    var mapping = Int(0)
    if role == GraphParameterRole.input_projection_weight:
        stride = Int(model.input_width())
        mapping = 1
    elif (
        role == GraphParameterRole.block_up_projection_weight
        or role == GraphParameterRole.block_gate_projection_weight
        or role == GraphParameterRole.output_projection_weight
    ):
        stride = Int(model.model_width())
        mapping = 1
    elif role == GraphParameterRole.block_down_projection_weight:
        stride = Int(model.intermediate_width())
        mapping = 2
    return _DeviceCohortMapping(Int(base), stride, mapping)
