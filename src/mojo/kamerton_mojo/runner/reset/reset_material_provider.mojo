"""Consumer-owned native reset provider; numerical addressing remains in PRNG-001."""

from std.collections import List
from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialProvider,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetTensorAxis,
    _RESET_MATERIAL_PROVIDER_IDENTITY,
    _RESET_MATERIAL_ROUTE_IDENTITY,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.random_number_generation.neuron_reset_material import (
    neuron_reset_slice_words,
)


def _tensor_material(
    descriptor: ParameterShapeDescriptor,
    axis: OptimizerResetTensorAxis,
    fixed: UInt64,
    words: List[UInt32],
) raises OptimizerStateError -> OptimizerResetTensorMaterial:
    var bytes = List[UInt8](capacity=len(words) * 4)
    for word in words:
        for shift in range(4):
            bytes.append(UInt8(word >> UInt32(8 * shift)))
    var sha = _hash(bytes)
    return OptimizerResetTensorMaterial(
        descriptor.canonical_name(), axis, fixed, UInt64(len(words)), bytes, sha
    )


@fieldwise_init
struct NativeResetMaterialProvider(OptimizerResetMaterialProvider):
    var model: ModelConfiguration
    var parameter_seed: UInt64
    var initialization_sha256: String

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) raises OptimizerStateError -> OptimizerResetMaterialResult:
        if (
            request.parameter_seed_identity()
            != _parameter_seed_identity(self.parameter_seed)
            or request.initialization_lineage_identity_sha256()
            != self.initialization_sha256
        ):
            raise OptimizerStateError.reset_material_provider_refused
        var plan: ParameterShapePlan
        try:
            plan = plan_parameter_shapes(self.model)
        except _:
            raise OptimizerStateError.reset_material_provider_refused
        var slices = List[OptimizerResetSliceMaterial](
            capacity=Int(request.selection_count())
        )
        for index in range(Int(request.selection_count())):
            var selection = request.selection_at(UInt64(index))
            var coordinate = selection.coordinate()
            var start = Int64(UInt64(1) + UInt64(4) * coordinate.block_number())
            var up: ParameterShapeDescriptor
            var gate: ParameterShapeDescriptor
            var down: ParameterShapeDescriptor
            try:
                up = plan.descriptor_at(start + 1)
                gate = plan.descriptor_at(start + 2)
                down = plan.descriptor_at(start + 3)
            except _:
                raise OptimizerStateError.reset_material_provider_refused
            var words = List[List[UInt32]]()
            try:
                for offset in range(3):
                    words.append(
                        neuron_reset_slice_words(
                            self.parameter_seed,
                            self.model.model_width(),
                            self.model.intermediate_width(),
                            self.model.block_count(),
                            coordinate.block_number(),
                            coordinate.intermediate_index(),
                            selection.neuron_reset_generation(),
                            UInt8(offset),
                        )
                    )
            except _:
                raise OptimizerStateError.reset_material_provider_refused
            var up_material = _tensor_material(
                up,
                OptimizerResetTensorAxis.row,
                coordinate.intermediate_index(),
                words[0],
            )
            var gate_material = _tensor_material(
                gate,
                OptimizerResetTensorAxis.row,
                coordinate.intermediate_index(),
                words[1],
            )
            var down_material = _tensor_material(
                down,
                OptimizerResetTensorAxis.column,
                coordinate.intermediate_index(),
                words[2],
            )
            slices.append(
                OptimizerResetSliceMaterial(
                    selection, up_material^, gate_material^, down_material^
                )
            )
        return OptimizerResetMaterialResult(
            request.copy(),
            String(_RESET_MATERIAL_PROVIDER_IDENTITY),
            request.parameter_seed_identity(),
            String(_RESET_MATERIAL_ROUTE_IDENTITY),
            self.initialization_sha256,
            slices^,
        )


@fieldwise_init
struct CapturedResetMaterialProvider(OptimizerResetMaterialProvider):
    """One private sampled response, reused for preparation and actual transaction."""

    var result: OptimizerResetMaterialResult

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) raises OptimizerStateError -> OptimizerResetMaterialResult:
        if not self.result.request_matches(request):
            raise OptimizerStateError.reset_material_provider_refused
        return self.result.copy()
