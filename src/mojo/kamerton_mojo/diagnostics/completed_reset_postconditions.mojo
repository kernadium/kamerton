"""Independent material, parameter, optimizer, and cohort postconditions."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    GraphParameterRole,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography.constant_time import _bytes_equal, _u32_equal
from kamerton_mojo.diagnostics.completed_reset_event import _event_slices
from kamerton_mojo.diagnostics.completed_reset_primitives import (
    _BINARY32_REPRESENTATION,
    _BLOCKWISE_Q8_BLOCK_SIZE,
    _BLOCKWISE_Q8_REPRESENTATION,
    _FP32_POSITIVE_ONE_BITS,
    _failure,
    _find_parameter,
    _hash_reset_slice,
    _require_binary32_payload,
    _require_byte_payload,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_authentication import (
    _selected_elements,
)
from kamerton_mojo.diagnostics.completed_reset_replay_types import (
    CompletedResetMaterialReplay,
    CompletedResetMaterialReplayRequest,
    CompletedResetMaterialSlice,
    CompletedResetMomentKind,
    CompletedResetQ8Replay,
    CompletedResetQ8ReplayRequest,
)
from kamerton_mojo.diagnostics.completed_reset_payload_types import (
    CompletedResetMomentSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_types import (
    CompletedResetStateSnapshot,
    CompletedResetEventSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_types import (
    CompletedResetValidationError,
    CompletedResetValidationRule,
)


def _descriptor(
    plan: ParameterShapePlan, parameter_index: Int64
) raises CompletedResetValidationError -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(parameter_index)
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)


def _descriptor_dimensions(
    descriptor: ParameterShapeDescriptor,
) raises CompletedResetValidationError -> List[UInt64]:
    try:
        return descriptor.shape().dimensions()
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)


def _require_material_payload(
    descriptor: ParameterShapeDescriptor,
    payload_role: UInt8,
    payload: CompletedResetMaterialSlice,
    event: CompletedResetEventSnapshot,
    slice_index: UInt64,
) raises CompletedResetValidationError:
    var values: List[UInt32]
    var expected_sha256: String
    var expected_count: UInt64
    var dimensions = _descriptor_dimensions(descriptor)
    var event_slice = event.selected_slice_at(slice_index)
    if payload_role == 0:
        var member = payload.up_projection_row()
        values = member.bits()
        expected_sha256 = event_slice.up_projection_row_sha256()
        expected_count = dimensions[1]
        _require_binary32_payload(
            member,
            expected_count,
            CompletedResetValidationRule.material_replay,
        )
    elif payload_role == 1:
        var member = payload.gate_projection_row()
        values = member.bits()
        expected_sha256 = event_slice.gate_projection_row_sha256()
        expected_count = dimensions[1]
        _require_binary32_payload(
            member,
            expected_count,
            CompletedResetValidationRule.material_replay,
        )
    else:
        var member = payload.down_projection_column()
        values = member.bits()
        expected_sha256 = event_slice.down_projection_column_sha256()
        expected_count = dimensions[0]
        _require_binary32_payload(
            member,
            expected_count,
            CompletedResetValidationRule.material_replay,
        )
    if (
        _hash_reset_slice(
            descriptor.canonical_name(),
            values,
            CompletedResetValidationRule.material_replay,
        )
        != expected_sha256
    ):
        raise _failure(CompletedResetValidationRule.material_replay)


def _authenticate_material[
    Replay: CompletedResetMaterialReplay
](
    configuration_sha256: String,
    before: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
    plan: ParameterShapePlan,
    replay: Replay,
) raises CompletedResetValidationError -> List[CompletedResetMaterialSlice]:
    var slices = _event_slices(event)
    var request = CompletedResetMaterialReplayRequest(
        configuration_sha256,
        before.parameter_generation_id(),
        event.parameter_seed(),
        event.initialization_identity_sha256(),
        slices,
    )
    var replayed: List[CompletedResetMaterialSlice]
    try:
        replayed = replay.replay_completed_reset_material(request)
    except _:
        raise _failure(CompletedResetValidationRule.material_replay)
    if UInt64(len(replayed)) != event.selected_slice_count():
        raise _failure(CompletedResetValidationRule.material_replay)
    for index in range(len(replayed)):
        var event_slice = event.selected_slice_at(UInt64(index))
        if replayed[index].selection() != event_slice:
            raise _failure(CompletedResetValidationRule.material_replay)
        var up_index = _find_parameter(
            plan,
            GraphParameterRole.block_up_projection_weight,
            event_slice.block_number(),
        )
        var gate_index = _find_parameter(
            plan,
            GraphParameterRole.block_gate_projection_weight,
            event_slice.block_number(),
        )
        var down_index = _find_parameter(
            plan,
            GraphParameterRole.block_down_projection_weight,
            event_slice.block_number(),
        )
        _require_material_payload(
            _descriptor(plan, up_index),
            0,
            replayed[index],
            event,
            UInt64(index),
        )
        _require_material_payload(
            _descriptor(plan, gate_index),
            1,
            replayed[index],
            event,
            UInt64(index),
        )
        _require_material_payload(
            _descriptor(plan, down_index),
            2,
            replayed[index],
            event,
            UInt64(index),
        )
    return replayed^


def _extract_parameter_slice(
    descriptor: ParameterShapeDescriptor,
    values: List[UInt32],
    intermediate_index: Int32,
) raises CompletedResetValidationError -> List[UInt32]:
    var dimensions = _descriptor_dimensions(descriptor)
    if (
        descriptor.graph_role() == GraphParameterRole.block_up_projection_weight
        or descriptor.graph_role()
        == GraphParameterRole.block_gate_projection_weight
    ):
        var width = dimensions[1]
        var start = UInt64(intermediate_index) * width
        var result = List[UInt32](capacity=Int(width))
        for offset in range(Int(width)):
            result.append(values[Int(start) + offset])
        return result^
    var rows = dimensions[0]
    var columns = dimensions[1]
    var result = List[UInt32](capacity=Int(rows))
    for row in range(Int(rows)):
        result.append(values[row * Int(columns) + Int(intermediate_index)])
    return result^


def _expected_material_values(
    material: CompletedResetMaterialSlice, role: GraphParameterRole
) -> List[UInt32]:
    if role == GraphParameterRole.block_up_projection_weight:
        return material.up_projection_row().bits()
    if role == GraphParameterRole.block_gate_projection_weight:
        return material.gate_projection_row().bits()
    return material.down_projection_column().bits()


def _require_parameter_postconditions(
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
    plan: ParameterShapePlan,
    material: List[CompletedResetMaterialSlice],
) raises CompletedResetValidationError:
    var slices = _event_slices(event)
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var selected = _selected_elements(descriptor, slices)
        var before_bits = (
            before.parameter_at(UInt64(parameter_index)).parameter().bits()
        )
        var after_bits = (
            after.parameter_at(UInt64(parameter_index)).parameter().bits()
        )
        for element_index in range(len(selected)):
            if (
                not selected[element_index]
                and before_bits[element_index] != after_bits[element_index]
            ):
                raise _failure(CompletedResetValidationRule.untouched_parameter)
    for slice_index in range(Int(event.selected_slice_count())):
        var slice = event.selected_slice_at(UInt64(slice_index))
        var roles: List[GraphParameterRole] = [
            GraphParameterRole.block_up_projection_weight,
            GraphParameterRole.block_gate_projection_weight,
            GraphParameterRole.block_down_projection_weight,
        ]
        for role in roles:
            var parameter_index = _find_parameter(
                plan, role, slice.block_number()
            )
            var descriptor = _descriptor(plan, parameter_index)
            var actual = _extract_parameter_slice(
                descriptor,
                after.parameter_at(UInt64(parameter_index)).parameter().bits(),
                slice.intermediate_index(),
            )
            if not _u32_equal(
                actual, _expected_material_values(material[slice_index], role)
            ):
                raise _failure(
                    CompletedResetValidationRule.selected_parameter_material
                )


def _require_binary32_moment(
    selected: List[Bool],
    before: CompletedResetMomentSnapshot,
    after: CompletedResetMomentSnapshot,
) raises CompletedResetValidationError:
    var before_bits = before.binary32_payload().bits()
    var after_bits = after.binary32_payload().bits()
    for index in range(len(selected)):
        var expected = UInt32(0) if selected[index] else before_bits[index]
        if after_bits[index] != expected:
            raise _failure(CompletedResetValidationRule.binary32_moment_image)


def _require_q8_moment[
    Replay: CompletedResetQ8Replay
](
    descriptor: ParameterShapeDescriptor,
    moment_kind: CompletedResetMomentKind,
    selected: List[Bool],
    before: CompletedResetMomentSnapshot,
    after: CompletedResetMomentSnapshot,
    replay: Replay,
) raises CompletedResetValidationError:
    var dimensions = _descriptor_dimensions(descriptor)
    var block_ordinal = Int32(-1)
    if descriptor.has_block_ordinal():
        try:
            block_ordinal = descriptor.block_ordinal()
        except _:
            raise _failure(CompletedResetValidationRule.input_authentication)
    var before_copy = before.copy()
    var request = CompletedResetQ8ReplayRequest(
        descriptor.canonical_name(),
        dimensions,
        descriptor.kind(),
        descriptor.graph_role(),
        descriptor.has_block_ordinal(),
        block_ordinal,
        moment_kind,
        before_copy^,
        selected,
    )
    var expected: CompletedResetMomentSnapshot
    try:
        expected = replay.replay_completed_reset_q8(request)
    except _:
        raise _failure(CompletedResetValidationRule.q8_moment_replay)
    if (
        expected.representation_id() != _BLOCKWISE_Q8_REPRESENTATION
        or expected.has_binary32()
        or not expected.has_codes()
        or not expected.has_scales()
    ):
        raise _failure(CompletedResetValidationRule.q8_moment_replay)
    var element_count = UInt64(len(selected))
    var scale_count = element_count // _BLOCKWISE_Q8_BLOCK_SIZE + (
        UInt64(0) if element_count % _BLOCKWISE_Q8_BLOCK_SIZE
        == 0 else UInt64(1)
    )
    _require_byte_payload(
        expected.codes_payload(),
        element_count,
        CompletedResetValidationRule.q8_moment_replay,
    )
    _require_binary32_payload(
        expected.scales_payload(),
        scale_count,
        CompletedResetValidationRule.q8_moment_replay,
    )
    if not _bytes_equal(
        expected.codes_payload().bytes(), after.codes_payload().bytes()
    ) or not _u32_equal(
        expected.scales_payload().bits(), after.scales_payload().bits()
    ):
        raise _failure(CompletedResetValidationRule.q8_moment_image)


def _require_optimizer_postconditions[
    Replay: CompletedResetQ8Replay
](
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
    plan: ParameterShapePlan,
    replay: Replay,
) raises CompletedResetValidationError:
    var slices = _event_slices(event)
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var selected = _selected_elements(descriptor, slices)
        var before_parameter = before.parameter_at(UInt64(parameter_index))
        var after_parameter = after.parameter_at(UInt64(parameter_index))
        var before_first = before_parameter.first_moment()
        var after_first = after_parameter.first_moment()
        var before_second = before_parameter.second_moment()
        var after_second = after_parameter.second_moment()
        if before_first.representation_id() == _BINARY32_REPRESENTATION:
            _require_binary32_moment(selected, before_first, after_first)
            _require_binary32_moment(selected, before_second, after_second)
        else:
            _require_q8_moment(
                descriptor,
                CompletedResetMomentKind.first,
                selected,
                before_first,
                after_first,
                replay,
            )
            _require_q8_moment(
                descriptor,
                CompletedResetMomentKind.second,
                selected,
                before_second,
                after_second,
                replay,
            )


def _is_selected_cohort(
    ordinal: UInt64, event: CompletedResetEventSnapshot
) -> Bool:
    for index in range(Int(event.selected_slice_count())):
        if (
            event.selected_slice_at(UInt64(index)).update_cohort_ordinal()
            == ordinal
        ):
            return True
    return False


def _require_cohort_postconditions(
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
) raises CompletedResetValidationError:
    var before_cohorts = before.cohorts()
    var after_cohorts = after.cohorts()
    var before_first = before_cohorts.first_beta_product().bits()
    var before_second = before_cohorts.second_beta_product().bits()
    var after_first = after_cohorts.first_beta_product().bits()
    var after_second = after_cohorts.second_beta_product().bits()
    if (
        len(before_first) != len(after_first)
        or len(before_second) != len(after_second)
        or before_cohorts.update_count() != after_cohorts.update_count()
    ):
        raise _failure(CompletedResetValidationRule.cohort_inventory)
    for index in range(len(after_first)):
        var ordinal = UInt64(index)
        var expected_first = _FP32_POSITIVE_ONE_BITS if _is_selected_cohort(
            ordinal, event
        ) else before_first[index]
        var expected_second = _FP32_POSITIVE_ONE_BITS if _is_selected_cohort(
            ordinal, event
        ) else before_second[index]
        if (
            after_first[index] != expected_first
            or after_second[index] != expected_second
        ):
            raise _failure(CompletedResetValidationRule.cohort_values)
