"""Optimizer-owned reset admission, replacement masks and cohort selection."""

from std.collections import (
    List,
)
from std.math import (
    isfinite,
)
from std.memory import (
    bitcast,
)
from kamerton_mojo.configuration import (
    GraphParameterRole,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_factory import (
    _Q8_BLOCK_SIZE,
    _cohort_count,
    _scale_count,
    _shape,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _OptimizerResidentState,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _AuthenticatedResetSlice,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _MAXIMUM_NEURON_RESET_GENERATION,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _authenticate_material_result,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _validate_reset_semantics,
    _coordinate_before,
    _intermediate_cohort_ordinal,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    _RESET_CONFIGURATION_IDENTITY,
    OptimizerResetCoordinate,
    OptimizerResetSelection,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256


def _replacement(
    descriptor: ParameterShapeDescriptor,
    logical_index: UInt64,
    slices: List[_AuthenticatedResetSlice],
) raises OptimizerStateError -> Optional[UInt32]:
    if not descriptor.has_block_ordinal():
        return Optional[UInt32]()
    var dimensions = _shape(descriptor).dimensions()
    if len(dimensions) != 2:
        return Optional[UInt32]()
    var role = descriptor.graph_role()
    for slice_index in range(len(slices)):
        var selection = slices[slice_index].selection
        var block_ordinal: UInt64
        try:
            block_ordinal = UInt64(descriptor.block_ordinal())
        except _:
            raise OptimizerStateError.invalid_reset_selection
        if block_ordinal != selection.coordinate().block_number():
            continue
        var intermediate = selection.coordinate().intermediate_index()
        if (
            role == GraphParameterRole.block_up_projection_weight
            and logical_index // dimensions[1] == intermediate
        ):
            return Optional[UInt32](
                slices[slice_index].up_projection_row[
                    Int(logical_index % dimensions[1])
                ]
            )
        if (
            role == GraphParameterRole.block_gate_projection_weight
            and logical_index // dimensions[1] == intermediate
        ):
            return Optional[UInt32](
                slices[slice_index].gate_projection_row[
                    Int(logical_index % dimensions[1])
                ]
            )
        if (
            role == GraphParameterRole.block_down_projection_weight
            and logical_index % dimensions[1] == intermediate
        ):
            return Optional[UInt32](
                slices[slice_index].down_projection_column[
                    Int(logical_index // dimensions[1])
                ]
            )
    return Optional[UInt32]()


def _resident_accept_reset(
    mut state: _OptimizerResidentState,
    var continuity: _OptimizerDeviceContinuity,
    generation: String,
):
    """Non-fallible logical half of the runner's joined publication."""
    state.generation = generation
    state.continuity = Optional[_OptimizerDeviceContinuity](continuity^)


@fieldwise_init
struct _ResidentParameterReset(Movable):
    var canonical_name: String
    var element_count: Int
    var uses_q8: Bool
    var selected: List[UInt8]
    var replacements: List[Float32]
    var touched_blocks: List[UInt8]
    var selected_element_count: UInt64


@fieldwise_init
struct _ResidentNumericalResetRequest(Movable):
    var parameters: List[_ResidentParameterReset]
    var cohort_mask: List[UInt8]
    var expected_selected_element_count: UInt64


@fieldwise_init
struct _ResidentResetRequest(Movable):
    var numerical: _ResidentNumericalResetRequest
    var continuity: _OptimizerDeviceContinuity

    def take_continuity(deinit self) -> _OptimizerDeviceContinuity:
        return self.continuity^


def _q8_scale_count(count: Int) -> Int:
    return Int(_scale_count(UInt64(count)))


def _reset_plan(model: ModelConfiguration) raises -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model)
    except _:
        raise Error("max_gpu_graph:reset_parameter_inventory_mismatch")


def _reset_descriptor(
    plan: ParameterShapePlan, index: Int
) raises -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(Int64(index))
    except _:
        raise Error("max_gpu_graph:reset_parameter_inventory_mismatch")


def _reset_selection(
    request: OptimizerResetMaterialRequest, index: UInt64
) raises -> OptimizerResetSelection:
    try:
        return request.selection_at(index)
    except _:
        raise Error("max_gpu_graph:invalid_reset_selection")


def _reset_cohort_ordinal(
    model: ModelConfiguration, coordinate: OptimizerResetCoordinate
) raises -> UInt64:
    try:
        return _intermediate_cohort_ordinal(model, coordinate)
    except _:
        raise Error("max_gpu_graph:invalid_reset_selection")


def _require_reset_selection_domain(
    model: ModelConfiguration,
    request: OptimizerResetMaterialRequest,
) raises:
    var previous_block = UInt64(0)
    var previous_intermediate = UInt64(0)
    for index in range(Int(request.selection_count())):
        var selection = _reset_selection(request, UInt64(index))
        var coordinate = selection.coordinate()
        if (
            coordinate.block_number() >= UInt64(model.block_count())
            or coordinate.intermediate_index()
            >= UInt64(model.intermediate_width())
            or selection.neuron_reset_generation() < UInt32(1)
            or selection.neuron_reset_generation()
            > _MAXIMUM_NEURON_RESET_GENERATION
            or selection.update_cohort_ordinal()
            != _reset_cohort_ordinal(model, coordinate)
        ):
            raise Error("max_gpu_graph:invalid_reset_selection")
        if index != 0:
            var previous = OptimizerResetCoordinate(
                _block_number=previous_block,
                _intermediate_index=previous_intermediate,
            )
            if not _coordinate_before(previous, coordinate):
                raise Error("max_gpu_graph:invalid_reset_selection")
        previous_block = coordinate.block_number()
        previous_intermediate = coordinate.intermediate_index()


def _resident_reset_request(
    model: ModelConfiguration,
    current: _OptimizerResidentState,
    generation: String,
    parameter_seed: UInt64,
    expected_configuration_sha256: String,
    expected_initialization_lineage_identity_sha256: String,
    request: OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
    expected_variant: String,
    var next_continuity: _OptimizerDeviceContinuity,
) raises -> _ResidentResetRequest:
    try:
        _validate_reset_semantics(
            request.record_versions(), request.prng_semantics_id()
        )
    except _:
        raise Error("max_gpu_graph:invalid_reset_authority")
    if current.generation != generation:
        raise Error("max_gpu_graph:optimizer_generation_mismatch")
    if (
        current.configuration.optimizer_variant().identifier()
        != expected_variant
    ):
        raise Error("max_gpu_graph:optimizer_variant_mismatch")
    if (
        not _is_lowercase_sha256(expected_configuration_sha256)
        or not _is_lowercase_sha256(
            expected_initialization_lineage_identity_sha256
        )
        or request.configuration_identity() != _RESET_CONFIGURATION_IDENTITY
        or request.configuration_sha256() != expected_configuration_sha256
        or request.current_parameter_generation_id() != generation
        or request.parameter_seed_identity()
        != _parameter_seed_identity(parameter_seed)
        or request.initialization_lineage_identity_sha256()
        != expected_initialization_lineage_identity_sha256
        or request.selection_count() == 0
        or request.selection_count() > UInt64(Int.MAX)
    ):
        raise Error("max_gpu_graph:invalid_reset_authority")
    _require_reset_selection_domain(model, request)
    var plan = _reset_plan(model)
    var slices: List[_AuthenticatedResetSlice]
    try:
        slices = _authenticate_material_result(model, plan, request, result)
    except error:
        raise Error("max_gpu_graph:" + error.identifier())
    if len(current.parameters) != Int(plan.descriptor_count()):
        raise Error("max_gpu_graph:optimizer_state_inventory_mismatch")
    var parameters = List[_ResidentParameterReset]()
    for index in range(len(current.parameters)):
        var descriptor = _reset_descriptor(plan, index)
        ref layout = current.parameters[index]
        if layout.canonical_name != descriptor.canonical_name():
            raise Error("max_gpu_graph:optimizer_state_inventory_mismatch")
        parameters.append(
            _reset_host_inputs(descriptor, slices, layout.uses_blockwise_q8())
        )
    var cohort_mask = _reset_cohort_mask(model, request)
    var expected = (
        UInt64(3) * request.selection_count() * UInt64(model.model_width())
    )
    return _ResidentResetRequest(
        _ResidentNumericalResetRequest(parameters^, cohort_mask^, expected),
        next_continuity^,
    )


def _reset_cohort_mask(
    model: ModelConfiguration, request: OptimizerResetMaterialRequest
) raises -> List[UInt8]:
    var cohort_mask = List[UInt8]()
    var cohort_count: UInt64
    try:
        cohort_count = _cohort_count(model)
    except error:
        raise Error("max_gpu_graph:" + error.identifier())
    for _ in range(Int(cohort_count)):
        cohort_mask.append(UInt8(0))
    for index in range(Int(request.selection_count())):
        var ordinal = _reset_selection(
            request, UInt64(index)
        ).update_cohort_ordinal()
        cohort_mask[Int(ordinal)] = UInt8(1)
    return cohort_mask^


def _reset_host_inputs(
    descriptor: ParameterShapeDescriptor,
    slices: List[_AuthenticatedResetSlice],
    uses_q8: Bool,
) raises -> _ResidentParameterReset:
    var element_count: Int
    try:
        element_count = Int(descriptor.shape().checked_element_count())
    except _:
        raise Error("max_gpu_graph:reset_parameter_inventory_mismatch")
    var selected = List[UInt8](capacity=element_count)
    var replacements = List[Float32](capacity=element_count)
    var touched_blocks = List[UInt8](capacity=_q8_scale_count(element_count))
    for _ in range(element_count):
        selected.append(UInt8(0))
        replacements.append(Float32(0))
    for _ in range(_q8_scale_count(element_count)):
        touched_blocks.append(UInt8(0))
    var selected_count = UInt64(0)
    for logical_index in range(element_count):
        var replacement: Optional[UInt32]
        try:
            replacement = _replacement(
                descriptor, UInt64(logical_index), slices
            )
        except error:
            raise Error("max_gpu_graph:" + error.identifier())
        if replacement:
            var value = bitcast[DType.float32](replacement.value())
            if not isfinite(value):
                raise Error("max_gpu_graph:invalid_reset_material")
            selected[logical_index] = UInt8(1)
            replacements[logical_index] = value
            touched_blocks[logical_index // Int(_Q8_BLOCK_SIZE)] = UInt8(1)
            selected_count += UInt64(1)
    return _ResidentParameterReset(
        descriptor.canonical_name(),
        element_count,
        uses_q8,
        selected^,
        replacements^,
        touched_blocks^,
        selected_count,
    )
