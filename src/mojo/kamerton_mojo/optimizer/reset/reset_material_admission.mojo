"""Authenticate reset material before any parameter or moment transition."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    GraphParameterRole,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    _RESET_MATERIAL_PROVIDER_IDENTITY,
    _RESET_MATERIAL_ROUTE_IDENTITY,
    OptimizerResetCoordinate,
    OptimizerResetSelection,
    OptimizerResetTensorAxis,
)
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialProvider,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetTensorMaterial,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _checked_add,
    _checked_multiply,
    _descriptor,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _FP32_EXPONENT_MASK,
)
from kamerton_mojo.optimizer.reset.reset_internal_types import (
    _AuthenticatedResetSlice,
)


def _material_request(
    request: OptimizerResetRequest,
    selections: List[OptimizerResetSelection],
) -> OptimizerResetMaterialRequest:
    var authorities = request.authorities()
    return OptimizerResetMaterialRequest(
        authorities.configuration_identity(),
        authorities.configuration_sha256(),
        authorities.current_parameter_generation_id(),
        authorities.parameter_seed_identity(),
        authorities.initialization_event_identity_sha256(),
        selections,
        authorities.prng_semantics_id(),
        authorities.record_versions(),
    )


def _decode_tensor_material(
    material: OptimizerResetTensorMaterial,
    descriptor: ParameterShapeDescriptor,
    expected_axis: OptimizerResetTensorAxis,
    expected_fixed_index: UInt64,
    expected_extent: UInt64,
) raises OptimizerStateError -> List[UInt32]:
    var payload = material.payload()
    var expected_byte_count = _checked_multiply(expected_extent, UInt64(4))
    if (
        material.parameter_name() != descriptor.canonical_name()
        or material.axis() != expected_axis
        or material.fixed_index() != expected_fixed_index
        or material.extent() != expected_extent
        or UInt64(len(payload)) != expected_byte_count
        or not _is_lowercase_sha256(material.payload_sha256())
        or not _digest_matches(_hash(payload), material.payload_sha256())
    ):
        raise OptimizerStateError.invalid_reset_material
    var values = List[UInt32](capacity=Int(expected_extent))
    for index in range(Int(expected_extent)):
        var offset = index * 4
        var bits = (
            UInt32(payload[offset])
            | UInt32(payload[offset + 1]) << UInt32(8)
            | UInt32(payload[offset + 2]) << UInt32(16)
            | UInt32(payload[offset + 3]) << UInt32(24)
        )
        if (bits & _FP32_EXPONENT_MASK) == _FP32_EXPONENT_MASK:
            raise OptimizerStateError.invalid_reset_material
        values.append(bits)
    return values^


def _block_descriptor(
    plan: ParameterShapePlan,
    coordinate: OptimizerResetCoordinate,
    within_block: UInt64,
    expected_role: GraphParameterRole,
) raises OptimizerStateError -> ParameterShapeDescriptor:
    var start = _checked_add(
        UInt64(1), _checked_multiply(coordinate.block_number(), UInt64(4))
    )
    var descriptor = _descriptor(plan, Int64(_checked_add(start, within_block)))
    if (
        descriptor.graph_role() != expected_role
        or not descriptor.has_block_ordinal()
    ):
        raise OptimizerStateError.invalid_reset_selection
    var block_ordinal: Int32
    try:
        block_ordinal = descriptor.block_ordinal()
    except _:
        raise OptimizerStateError.invalid_reset_selection
    if UInt64(block_ordinal) != coordinate.block_number():
        raise OptimizerStateError.invalid_reset_selection
    return descriptor^


def _authenticate_material_result(
    model: ModelConfiguration,
    plan: ParameterShapePlan,
    request: OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
) raises OptimizerStateError -> List[_AuthenticatedResetSlice]:
    if (
        not result.request_matches(request)
        or result.provider_identity() != _RESET_MATERIAL_PROVIDER_IDENTITY
        or result.seed_identity() != request.parameter_seed_identity()
        or result.route_identity() != _RESET_MATERIAL_ROUTE_IDENTITY
        or result.initialization_lineage_identity_sha256()
        != request.initialization_lineage_identity_sha256()
        or result.slice_count() != request.selection_count()
    ):
        raise OptimizerStateError.invalid_reset_material
    var slices = List[_AuthenticatedResetSlice](
        capacity=Int(request.selection_count())
    )
    for index in range(Int(request.selection_count())):
        var expected = request.selection_at(UInt64(index))
        var material = result.slice_at(UInt64(index))
        if material.selection() != expected:
            raise OptimizerStateError.invalid_reset_material
        var up = _block_descriptor(
            plan,
            expected.coordinate(),
            UInt64(1),
            GraphParameterRole.block_up_projection_weight,
        )
        var gate = _block_descriptor(
            plan,
            expected.coordinate(),
            UInt64(2),
            GraphParameterRole.block_gate_projection_weight,
        )
        var down = _block_descriptor(
            plan,
            expected.coordinate(),
            UInt64(3),
            GraphParameterRole.block_down_projection_weight,
        )
        var up_bits = _decode_tensor_material(
            material.up_projection_row(),
            up,
            OptimizerResetTensorAxis.row,
            expected.coordinate().intermediate_index(),
            UInt64(model.model_width()),
        )
        var gate_bits = _decode_tensor_material(
            material.gate_projection_row(),
            gate,
            OptimizerResetTensorAxis.row,
            expected.coordinate().intermediate_index(),
            UInt64(model.model_width()),
        )
        var down_bits = _decode_tensor_material(
            material.down_projection_column(),
            down,
            OptimizerResetTensorAxis.column,
            expected.coordinate().intermediate_index(),
            UInt64(model.model_width()),
        )
        slices.append(
            _AuthenticatedResetSlice(expected, up_bits^, gate_bits^, down_bits^)
        )
    return slices^


def _authenticate_material[
    ResetMaterialProvider: OptimizerResetMaterialProvider
](
    model: ModelConfiguration,
    plan: ParameterShapePlan,
    provider: ResetMaterialProvider,
    request: OptimizerResetMaterialRequest,
) raises OptimizerStateError -> List[_AuthenticatedResetSlice]:
    var result: OptimizerResetMaterialResult
    try:
        result = provider.materialize_reset_material(request)
    except _:
        raise OptimizerStateError.reset_material_provider_refused
    return _authenticate_material_result(model, plan, request, result)
