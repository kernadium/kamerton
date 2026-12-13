"""Backend-free optimizer policy for resident freeze and touched-block transitions."""

from std.collections import List
from kamerton_mojo.configuration import (
    GraphParameterRole,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.optimizer.cohort_mapping import (
    _cohort_ordinal,
    _device_cohort_mapping,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_factory import (
    _cohort_count,
    _descriptor,
    _shape,
    _uses_blockwise_q8,
)
from kamerton_mojo.optimizer.freeze_selection import (
    OptimizerFreezeSelection,
)


@fieldwise_init
struct _OptimizerDeviceParameterPlan(Movable):
    var canonical_name: String
    var element_count: Int
    var uses_q8: Bool
    var decay_enabled: Bool
    var cohort_base: Int
    var cohort_stride: Int
    var cohort_mapping: Int
    var touched_blocks: List[UInt8]


@fieldwise_init
struct _OptimizerDeviceUpdatePlan(Movable):
    var active_cohorts: List[UInt8]
    var parameters: List[_OptimizerDeviceParameterPlan]


def _device_update_plan(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    selection: OptimizerFreezeSelection,
) raises OptimizerStateError -> _OptimizerDeviceUpdatePlan:
    selection._require_layout(model)
    var cohort_count = _cohort_count(model)
    if cohort_count > UInt64(Int32.MAX):
        raise OptimizerStateError.extent_unrepresentable
    var active = List[UInt8](capacity=Int(cohort_count))
    for ordinal in range(Int(cohort_count)):
        active.append(
            UInt8(0) if selection._is_frozen(UInt64(ordinal)) else UInt8(1)
        )
    var shape_plan: ParameterShapePlan
    try:
        shape_plan = ParameterShapePlan(model)
    except _:
        raise OptimizerStateError.parameter_plan_mismatch
    var parameters = List[_OptimizerDeviceParameterPlan]()
    for index in range(Int(shape_plan.descriptor_count())):
        var descriptor = _descriptor(shape_plan, Int64(index))
        var count: UInt64
        try:
            count = _shape(descriptor).checked_element_count()
        except _:
            raise OptimizerStateError.parameter_plan_mismatch
        if count > UInt64(Int32.MAX):
            raise OptimizerStateError.extent_unrepresentable
        var touched = List[UInt8](capacity=(Int(count) + 255) // 256)
        for start in range(0, Int(count), 256):
            var any_active = False
            for logical_index in range(start, min(start + 256, Int(count))):
                var ordinal = _cohort_ordinal(
                    model, descriptor, UInt64(logical_index)
                )
                if active[Int(ordinal)] != 0:
                    any_active = True
            touched.append(UInt8(1) if any_active else UInt8(0))
        var mapping = _device_cohort_mapping(model, descriptor)
        parameters.append(
            _OptimizerDeviceParameterPlan(
                descriptor.canonical_name(),
                Int(count),
                _uses_blockwise_q8(optimizer.optimizer_variant(), descriptor),
                descriptor.graph_role()
                != GraphParameterRole.output_projection_bias,
                mapping.cohort_base,
                mapping.cohort_stride,
                mapping.cohort_mapping,
                touched^,
            )
        )
    return _OptimizerDeviceUpdatePlan(active^, parameters^)
