"""Ordinary graph TensorPack inventories and exact storage-bit projections."""

from std.collections import Dict, List
from std.math import isfinite
from std.memory import bitcast
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
)

from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.tensorpack import (
    read_tensor_pack,
    write_tensor_pack,
    ResourceBudget,
    TensorRecord,
)
from kamerton_mojo.tensorpack.tensor_view_projection import (
    _record_from_view,
    _view_from_record,
)


struct _InputRoleIndex(Movable):
    """Input positions by declared role, for lookups repeated once per step.

    Built once from a request's inputs; `position` must receive that same
    list, which it checks by length. A repeated or absent role keeps its
    usage refusal. One-off lookups use `_payload_position` instead.
    """

    var _input_count: Int
    var _positions: Dict[String, Int]
    var _repeated: Dict[String, Bool]

    def __init__(out self, inputs: List[RunnerInputPayload]):
        self._input_count = len(inputs)
        self._positions = Dict[String, Int]()
        self._repeated = Dict[String, Bool]()
        for index in range(len(inputs)):
            var role = inputs[index].name()
            if role in self._positions:
                self._repeated[role] = True
            else:
                self._positions[role] = index

    def position(
        self, inputs: List[RunnerInputPayload], role: String
    ) raises OperationFailure -> Int:
        """The index in `inputs` of the one input declared as `role`."""
        if len(inputs) != self._input_count:
            raise _usage("input_role_index_list_mismatch")
        if role in self._repeated:
            raise _usage("duplicate_artifact_role:" + role)
        if role not in self._positions:
            raise _usage("missing_artifact_role:" + role)
        try:
            return self._positions[role]
        except _:
            raise _usage("missing_artifact_role:" + role)


def _payload_position(
    inputs: List[RunnerInputPayload], role: String
) raises OperationFailure -> Int:
    """The index of the one input declared as `role`, found by one scan."""
    var found = -1
    for index in range(len(inputs)):
        if inputs[index].has_name(role):
            if found != -1:
                raise _usage("duplicate_artifact_role:" + role)
            found = index
    if found == -1:
        raise _usage("missing_artifact_role:" + role)
    return found


def _payload(
    inputs: List[RunnerInputPayload], role: String
) raises OperationFailure -> RunnerInputPayload:
    return inputs[_payload_position(inputs, role)].copy()


def _payload_reference(
    inputs: List[RunnerInputPayload], role: String
) raises OperationFailure -> ArtifactReference:
    """The reference declared as `role`, without copying its payload bytes."""
    return inputs[_payload_position(inputs, role)].reference()


def _payload_bytes(
    inputs: List[RunnerInputPayload], role: String
) raises OperationFailure -> List[UInt8]:
    """One copy of the bytes declared as `role`."""
    return inputs[_payload_position(inputs, role)].bytes()


def _target(
    configuration: ConfigurationRecord, payload: RunnerInputPayload
) raises OperationFailure -> TensorView:
    var workload: WorkloadConfiguration
    try:
        workload = configuration.workload_configuration()
    except _:
        raise _usage("loss_workload_absent")
    var model = configuration.model_configuration()
    var mse = workload.matches_loss_identity("mean_squared_error")
    var shape: List[UInt64] = [UInt64(workload.batch_size())]
    if mse:
        shape.append(UInt64(model.output_width()))
    return decode_tensor_view(
        payload, "target", shape, "fp32" if mse else "uint32"
    )


def decode_tensor_view(
    payload: RunnerInputPayload,
    tensor_name: String,
    dimensions: List[UInt64],
    data_type: String,
) raises OperationFailure -> TensorView:
    """Authenticate immutable bytes before checking the exact single-tensor inventory."""
    var bytes = payload.bytes()
    var reference = payload.reference()
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _usage("invalid_tensor_artifact_count")
    if UInt64(len(bytes)) != count:
        raise _io("tensor_artifact_byte_count_mismatch")
    var records: List[TensorRecord]
    try:
        var pack = read_tensor_pack(
            bytes, reference.sha256(), ResourceBudget(count, 1, count)
        )
        records = pack.records()
    except _:
        raise _io("invalid_tensorpack_artifact")
    if len(records) != 1:
        raise _usage("single_tensor_inventory_required")
    var record: TensorRecord
    try:
        record = records[0].copy()
    except _:
        raise _io("tensor_record_retention_failed")
    if (
        record.name() != tensor_name
        or record.element_data_type().identifier() != data_type
        or record.shape() != dimensions
    ):
        raise _usage("tensor_name_dtype_or_shape_mismatch")
    try:
        return _view_from_record(record)
    except _:
        raise _usage("tensor_view_materialization_failed")


def encode_tensor_view(
    name: String, view: TensorView
) raises OperationFailure -> List[UInt8]:
    """Serialize logical storage words without conversion, arithmetic or another rounding boundary."""
    var records = List[TensorRecord]()
    try:
        records.append(_record_from_view(name, view))
        return write_tensor_pack(
            records,
            ResourceBudget(UInt64.MAX, 1, UInt64(len(records[0].payload()))),
        )
    except _:
        raise _io("tensor_output_encoding_failed")


def max_forward_view(
    var bits: List[UInt64], var dimensions: List[UInt64], dtype: String
) raises OperationFailure -> TensorView:
    try:
        return TensorView.contiguous(
            bits^,
            dimensions,
            ElementDataType.from_identifier(dtype),
        )
    except _:
        raise OperationFailure(1, False, "max_forward_output_view_invalid")


def _encode_max_forward_view(
    name: String,
    var bits: List[UInt64],
    var dimensions: List[UInt64],
    dtype: String,
) raises OperationFailure -> List[UInt8]:
    var output = max_forward_view(bits^, dimensions^, dtype)
    try:
        return encode_tensor_view(name, output)
    except _:
        raise OperationFailure(1, False, "max_forward_output_encoding_failed")


def _unpack_fp32_values(view: TensorView) -> List[Float32]:
    var values = List[Float32]()
    for bits in view.storage_bits():
        values.append(bitcast[DType.float32](UInt32(bits)))
    return values^


def _unpack_target_values(
    configuration: ConfigurationRecord,
    target: TensorView,
    validate_values: Bool = False,
) raises OperationFailure -> Tuple[List[Float32], List[UInt32]]:
    var workload = configuration._workload.value()
    var mse = workload.matches_loss_identity("mean_squared_error")
    var output_width = UInt64(
        configuration.model_configuration().output_width()
    )
    var targets = List[Float32]()
    var classes = List[UInt32]()
    for bits in target.storage_bits():
        if mse:
            var value = bitcast[DType.float32](UInt32(bits))
            if validate_values and not isfinite(value):
                raise OperationFailure(3, False, "non_finite")
            targets.append(value)
        else:
            if validate_values and bits >= output_width:
                raise _usage("class_index_out_of_range")
            classes.append(UInt32(bits))
    return (targets^, classes^)
