"""Atomic construction of one complete fresh OPT-STATE-001 candidate."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.data_type import checked_add_u64, checked_multiply_u64
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.parameter_source import OptimizerParameterSource
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorage,
    OptimizerMomentStorageKind,
    OptimizerParameterMomentState,
    OptimizerState,
    UpdateCohortAgeState,
)


# Contract: OPT-STATE-001 /normative_value/codec_format_layer_all_producers_and_consumers/block_layout.
# One q8 scale per 256-element block of one parameter; a change alters every
# blockwise-q8 optimizer state artifact and its scale count.
comptime _Q8_BLOCK_SIZE = UInt64(256)
# Contract: OPT-STATE-001 /normative_value/codec_format_layer_all_producers_and_consumers/eligibility.
# Only matrix weights with at least 4096 elements store q8 moments; a change
# moves parameters between the q8 and fp32 moment storage kinds.
comptime _Q8_ELEMENT_THRESHOLD = UInt64(4096)
comptime _FP32_POSITIVE_ZERO_BITS = UInt32(0)
comptime _FP32_POSITIVE_ONE_BITS = UInt32(0x3F800000)
comptime _FP32_EXPONENT_MASK = UInt32(0x7F800000)


def _checked_add(
    left: UInt64, right: UInt64
) raises OptimizerStateError -> UInt64:
    return checked_add_u64(
        left, right, OptimizerStateError.extent_unrepresentable
    )


def _checked_multiply(
    left: UInt64, right: UInt64
) raises OptimizerStateError -> UInt64:
    return checked_multiply_u64(
        left, right, OptimizerStateError.extent_unrepresentable
    )


def _require_list_extent(
    element_count: UInt64, element_byte_count: UInt64
) raises OptimizerStateError:
    if (
        element_count > UInt64(Int.MAX)
        or element_byte_count != 0
        and element_count > UInt64(Int.MAX) // element_byte_count
    ):
        raise OptimizerStateError.extent_unrepresentable


def _descriptor(
    plan: ParameterShapePlan, parameter_index: Int64
) raises OptimizerStateError -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(parameter_index)
    except _:
        raise OptimizerStateError.parameter_plan_mismatch


def _shape(
    descriptor: ParameterShapeDescriptor,
) raises OptimizerStateError -> TensorShape:
    try:
        return descriptor.shape()
    except _:
        raise OptimizerStateError.parameter_plan_mismatch


def _plan(
    model_configuration: ModelConfiguration,
) raises OptimizerStateError -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model_configuration)
    except _:
        raise OptimizerStateError.configuration


def _cohort_count(
    model_configuration: ModelConfiguration,
) raises OptimizerStateError -> UInt64:
    var model_width = UInt64(model_configuration.model_width())
    var intermediate_width = UInt64(model_configuration.intermediate_width())
    var block_count = UInt64(model_configuration.block_count())
    var output_width = UInt64(model_configuration.output_width())
    var one_block = _checked_add(model_width, intermediate_width)
    return _checked_add(
        _checked_add(
            _checked_multiply(UInt64(2), model_width),
            _checked_multiply(block_count, one_block),
        ),
        output_width,
    )


def _scale_count(element_count: UInt64) -> UInt64:
    return element_count // _Q8_BLOCK_SIZE + (
        UInt64(0) if element_count % _Q8_BLOCK_SIZE == 0 else UInt64(1)
    )


def _uses_blockwise_q8(
    optimizer_variant: OptimizerVariant,
    descriptor: ParameterShapeDescriptor,
) raises OptimizerStateError -> Bool:
    return (
        optimizer_variant.identifier() == "hybrid_blockwise_adamw8bit"
        and descriptor.kind() == ParameterKind.matrix_weight
        and _shape(descriptor).checked_element_count() >= _Q8_ELEMENT_THRESHOLD
    )


def _preflight(
    optimizer_variant: OptimizerVariant,
    plan: ParameterShapePlan,
    cohort_count: UInt64,
) raises OptimizerStateError:
    var parameter_count = plan.descriptor_count()
    if parameter_count < 0:
        raise OptimizerStateError.extent_unrepresentable
    _require_list_extent(UInt64(parameter_count), UInt64(1))
    _require_list_extent(cohort_count, UInt64(4))
    for parameter_index in range(Int(parameter_count)):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var element_count = _shape(descriptor).checked_element_count()
        if _uses_blockwise_q8(optimizer_variant, descriptor):
            _require_list_extent(element_count, UInt64(1))
            _require_list_extent(_scale_count(element_count), UInt64(4))
        else:
            _require_list_extent(element_count, UInt64(4))


def _authenticate_parameter_source[
    SourceType: OptimizerParameterSource
](
    plan: ParameterShapePlan, source: SourceType
) raises OptimizerStateError -> String:
    var initial_count = source.parameter_count()
    if initial_count != UInt64(plan.descriptor_count()):
        raise OptimizerStateError.parameter_plan_mismatch
    var initial_generation = source.parameter_generation_id()
    if not _is_lowercase_sha256(initial_generation):
        raise OptimizerStateError.invalid_parameter_generation_id
    for parameter_index in range(Int(plan.descriptor_count())):
        var logical_parameter_index = UInt64(parameter_index)
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var expected_shape = _shape(descriptor)
        var observed_name = source.parameter_name_at(logical_parameter_index)
        var observed_shape = source.parameter_shape_at(logical_parameter_index)
        if (
            observed_name != descriptor.canonical_name()
            or observed_shape != expected_shape.dimensions()
        ):
            raise OptimizerStateError.parameter_plan_mismatch
        for logical_index in range(Int(expected_shape.checked_element_count())):
            var wide_bits = source.parameter_logical_bits_at(
                logical_parameter_index, UInt64(logical_index)
            )
            if (
                wide_bits > UInt64(UInt32.MAX)
                or (UInt32(wide_bits) & _FP32_EXPONENT_MASK)
                == _FP32_EXPONENT_MASK
            ):
                raise OptimizerStateError.nonfinite_parameter_value
    var final_generation = source.parameter_generation_id()
    if not _is_lowercase_sha256(final_generation):
        raise OptimizerStateError.invalid_parameter_generation_id
    if (
        source.parameter_count() != initial_count
        or final_generation != initial_generation
    ):
        raise OptimizerStateError.parameter_source_changed
    return initial_generation


def _filled_u32(
    element_count: UInt64, value: UInt32
) raises OptimizerStateError -> List[UInt32]:
    _require_list_extent(element_count, UInt64(4))
    return List[UInt32](length=Int(element_count), fill=value)


def _filled_u8(
    element_count: UInt64, value: UInt8
) raises OptimizerStateError -> List[UInt8]:
    _require_list_extent(element_count, UInt64(1))
    return List[UInt8](length=Int(element_count), fill=value)


def _fresh_moment(
    optimizer_variant: OptimizerVariant,
    descriptor: ParameterShapeDescriptor,
    moment_kind: OptimizerMomentKind,
) raises OptimizerStateError -> OptimizerMomentStorage:
    var element_count = _shape(descriptor).checked_element_count()
    if _uses_blockwise_q8(optimizer_variant, descriptor):
        var empty_fp32 = List[UInt32]()
        var zero_code = UInt8(
            127
        ) if moment_kind == OptimizerMomentKind.first else UInt8(0)
        var codes = _filled_u8(element_count, zero_code)
        var scales = _filled_u32(
            _scale_count(element_count), _FP32_POSITIVE_ZERO_BITS
        )
        return OptimizerMomentStorage(
            OptimizerMomentStorageKind.blockwise_q8,
            moment_kind,
            empty_fp32^,
            codes^,
            scales^,
        )
    var values = _filled_u32(element_count, _FP32_POSITIVE_ZERO_BITS)
    var empty_codes = List[UInt8]()
    var empty_scales = List[UInt32]()
    return OptimizerMomentStorage(
        OptimizerMomentStorageKind.fp32,
        moment_kind,
        values^,
        empty_codes^,
        empty_scales^,
    )


def create_state[
    SourceType: OptimizerParameterSource
](
    optimizer_configuration: OptimizerConfiguration,
    model_configuration: ModelConfiguration,
    source: SourceType,
) raises OptimizerStateError -> OptimizerState:
    """Authenticate one generation, then publish complete fresh optimizer state."""

    var plan = _plan(model_configuration)
    var cohort_count = _cohort_count(model_configuration)
    var optimizer_variant = optimizer_configuration.optimizer_variant()
    _preflight(optimizer_variant, plan, cohort_count)
    var generation = _authenticate_parameter_source(plan, source)
    var parameter_states = List[OptimizerParameterMomentState](
        capacity=Int(plan.descriptor_count())
    )
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var first = _fresh_moment(
            optimizer_variant, descriptor, OptimizerMomentKind.first
        )
        var second = _fresh_moment(
            optimizer_variant, descriptor, OptimizerMomentKind.second
        )
        parameter_states.append(
            OptimizerParameterMomentState(
                descriptor^,
                first^,
                second^,
            )
        )
    var first_products = _filled_u32(cohort_count, _FP32_POSITIVE_ONE_BITS)
    var second_products = _filled_u32(cohort_count, _FP32_POSITIVE_ONE_BITS)
    var cohort_ages = UpdateCohortAgeState(
        first_products^, second_products^, UInt64(0)
    )
    return OptimizerState(
        optimizer_variant,
        parameter_states^,
        cohort_ages^,
        generation,
    )
