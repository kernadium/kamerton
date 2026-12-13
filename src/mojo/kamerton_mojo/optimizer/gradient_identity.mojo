"""Backend-free current TensorPack identity plan for resident fp32 gradients."""

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_factory import (
    _descriptor,
    _shape,
)
from kamerton_mojo.tensorpack import ResourceBudget, TensorRecord
from kamerton_mojo.tensorpack.encoding import (
    _TensorPackPayloadLayout,
    _tensor_pack_payload_layout,
)


def _gradient_identity_layout(
    model: ModelConfiguration,
) raises OptimizerStateError -> _TensorPackPayloadLayout:
    var plan: ParameterShapePlan
    try:
        plan = ParameterShapePlan(model)
    except _:
        raise OptimizerStateError.parameter_plan_mismatch
    var records = List[TensorRecord]()
    var fp32: ElementDataType
    try:
        fp32 = ElementDataType.from_identifier("fp32")
    except _:
        raise OptimizerStateError.configuration
    for index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(index))
        var shape = _shape(descriptor)
        var count = shape.checked_element_count()
        var dimensions = shape.dimensions()
        if count > UInt64(Int32.MAX) // UInt64(4):
            raise OptimizerStateError.extent_unrepresentable
        var payload = List[UInt8](length=Int(count * UInt64(4)), fill=0)
        try:
            records.append(
                TensorRecord(
                    descriptor.canonical_name(), fp32, dimensions, payload
                )
            )
        except _:
            raise OptimizerStateError.parameter_plan_mismatch
    var layout: _TensorPackPayloadLayout
    try:
        layout = _tensor_pack_payload_layout(
            records,
            ResourceBudget(UInt64(Int32.MAX), UInt32.MAX, UInt64(Int32.MAX)),
        )
    except _:
        raise OptimizerStateError.extent_unrepresentable
    return layout^


@fieldwise_init
struct _OwnedGradientIdentityFields(Movable):
    var template: Optional[List[UInt8]]
    var payload_offsets: Optional[List[Int]]
    var crc_offsets: Optional[List[Int]]


@fieldwise_init
struct GradientIdentityTransportLayout(Movable):
    """Owned bytes/offsets for device upload; no TensorPack serializer object."""

    var template: List[UInt8]
    var payload_offsets: List[Int]
    var crc_offsets: List[Int]

    def take_fields(deinit self) -> _OwnedGradientIdentityFields:
        return _OwnedGradientIdentityFields(
            Optional[List[UInt8]](self.template^),
            Optional[List[Int]](self.payload_offsets^),
            Optional[List[Int]](self.crc_offsets^),
        )


def gradient_identity_transport_layout(
    model: ModelConfiguration,
) raises OptimizerStateError -> GradientIdentityTransportLayout:
    var layout = _gradient_identity_layout(model)
    return GradientIdentityTransportLayout(
        layout.template.copy(),
        layout.payload_offsets.copy(),
        layout.crc_offsets.copy(),
    )
