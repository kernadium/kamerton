"""Deterministic reset slice sampling and faulting material-provider fixtures."""

from std.collections import List
from std.memory import bitcast
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    GraphParameterRole,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer import (
    OptimizerResetMaterialProvider,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial,
    OptimizerStateError,
)
from kamerton_mojo.random_number_generation.normal_conversion import (
    _indexed_neuron_reset_normal,
    _neuron_reset_normal_address,
)
from kamerton_mojo.random_number_generation.parameter_scale import (
    _inverse_square_root32,
    _multiply_positive_normal32,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)
from tests.byte_support import _u32_le_payload
from tests.graph.graph_forward_support import _model
from tests.optimizer.reset.optimizer_reset_state_support import (
    _FAULT_ROUTE,
    _FAULT_NONFINITE,
    _FAULT_PROVIDER,
)


def _material_values(
    model: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    role: GraphParameterRole,
    selection: OptimizerResetSelection,
) raises -> List[UInt32]:
    var normal_math: _StrictNormalMath
    try:
        normal_math = _StrictNormalMath()
    except error:
        raise Error("unexpected_reset_math_refusal:" + error.identifier())
    var coordinate = selection.coordinate()
    var ordinal = UInt64(1) + UInt64(3) * coordinate.block_number()
    if role == GraphParameterRole.block_gate_projection_weight:
        ordinal += UInt64(1)
    elif role == GraphParameterRole.block_down_projection_weight:
        ordinal += UInt64(2)
    var scale: Float32
    try:
        scale = _inverse_square_root32(model.model_width())
        if role == GraphParameterRole.block_down_projection_weight:
            scale = _multiply_positive_normal32(
                _inverse_square_root32(model.intermediate_width()),
                _inverse_square_root32(model.block_count()),
            )
    except error:
        raise Error("unexpected_reset_scale_refusal:" + error.identifier())
    var result = List[UInt32](capacity=Int(model.model_width()))
    for model_index in range(Int(model.model_width())):
        var element_index = coordinate.intermediate_index() * UInt64(
            model.model_width()
        ) + UInt64(model_index)
        if role == GraphParameterRole.block_down_projection_weight:
            element_index = (
                UInt64(model_index) * UInt64(model.intermediate_width())
                + coordinate.intermediate_index()
            )
        var normal: Float32
        try:
            normal = _indexed_neuron_reset_normal(
                initialization_input.parameter_seed(),
                ordinal,
                element_index,
                selection.neuron_reset_generation(),
                normal_math,
            )
        except error:
            raise Error("unexpected_reset_sample_refusal:" + error.identifier())
        result.append(
            bitcast[DType.uint32](normal_math.multiply32(normal, scale))
        )
    return result^


def _tensor_material(
    descriptor: ParameterShapeDescriptor,
    axis: OptimizerResetTensorAxis,
    fixed_index: UInt64,
    values: List[UInt32],
) raises -> OptimizerResetTensorMaterial:
    var payload = _u32_le_payload(values)
    var digest: String
    try:
        digest = _sha256_hex(payload)
    except _:
        raise Error("unexpected_reset_payload_hash_refusal")
    return OptimizerResetTensorMaterial(
        descriptor.canonical_name(),
        axis,
        fixed_index,
        UInt64(len(values)),
        payload,
        digest,
    )


@fieldwise_init
struct _Provider(OptimizerResetMaterialProvider):
    var _model: ModelConfiguration
    var _initialization_input: AuthenticatedInitializationInput
    var _fault: UInt8

    def _materialize_slice(
        self,
        plan: ParameterShapePlan,
        selection: OptimizerResetSelection,
    ) raises OptimizerStateError -> OptimizerResetSliceMaterial:
        var start = Int64(
            UInt64(1) + UInt64(4) * selection.coordinate().block_number()
        )
        var up: ParameterShapeDescriptor
        var gate: ParameterShapeDescriptor
        var down: ParameterShapeDescriptor
        try:
            up = plan.descriptor_at(start + 1)
            gate = plan.descriptor_at(start + 2)
            down = plan.descriptor_at(start + 3)
        except _:
            raise OptimizerStateError.reset_material_provider_refused
        var up_values: List[UInt32]
        var gate_values: List[UInt32]
        var down_values: List[UInt32]
        try:
            up_values = _material_values(
                self._model,
                self._initialization_input,
                GraphParameterRole.block_up_projection_weight,
                selection,
            )
            gate_values = _material_values(
                self._model,
                self._initialization_input,
                GraphParameterRole.block_gate_projection_weight,
                selection,
            )
            down_values = _material_values(
                self._model,
                self._initialization_input,
                GraphParameterRole.block_down_projection_weight,
                selection,
            )
        except _:
            raise OptimizerStateError.reset_material_provider_refused
        if self._fault == _FAULT_NONFINITE:
            up_values[0] = UInt32(0x7FC00000)
        var up_material: OptimizerResetTensorMaterial
        var gate_material: OptimizerResetTensorMaterial
        var down_material: OptimizerResetTensorMaterial
        try:
            up_material = _tensor_material(
                up,
                OptimizerResetTensorAxis.row,
                selection.coordinate().intermediate_index(),
                up_values,
            )
            gate_material = _tensor_material(
                gate,
                OptimizerResetTensorAxis.row,
                selection.coordinate().intermediate_index(),
                gate_values,
            )
            down_material = _tensor_material(
                down,
                OptimizerResetTensorAxis.column,
                selection.coordinate().intermediate_index(),
                down_values,
            )
        except _:
            raise OptimizerStateError.reset_material_provider_refused
        return OptimizerResetSliceMaterial(
            selection, up_material^, gate_material^, down_material^
        )

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) raises OptimizerStateError -> OptimizerResetMaterialResult:
        if self._fault == _FAULT_PROVIDER:
            raise OptimizerStateError.reset_material_provider_refused
        var plan: ParameterShapePlan
        try:
            plan = plan_parameter_shapes(self._model)
        except _:
            raise OptimizerStateError.reset_material_provider_refused
        var slices = List[OptimizerResetSliceMaterial](
            capacity=Int(request.selection_count())
        )
        for index in range(Int(request.selection_count())):
            var selection = request.selection_at(UInt64(index))
            slices.append(self._materialize_slice(plan, selection))
        var echo = request.copy()
        var route = "kamerton:prng:neuron-reset-weight-slices:1"
        if self._fault == _FAULT_ROUTE:
            route = "foreign-route"
        return OptimizerResetMaterialResult(
            echo^,
            "kamerton:reset-material-provider:1.0",
            request.parameter_seed_identity(),
            route,
            request.initialization_lineage_identity_sha256(),
            slices^,
        )


def _address_refusal(
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    neuron_reset_generation: UInt32,
    sampler_attempt: UInt32,
) -> String:
    try:
        _ = _neuron_reset_normal_address(
            random_matrix_ordinal,
            element_index,
            neuron_reset_generation,
            sampler_attempt,
        )
    except error:
        return error.identifier()
    return "not_refused"
