"""Current snapshot inventories derived from plans and authenticated complete TensorPacks."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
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
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)
from kamerton_mojo.tensorpack.element_data_type import (
    _element_data_type_code,
)
from kamerton_mojo.tensorpack.wire import (
    _checked_add_typed,
    _padding_for,
    _FILE_HEADER_BYTES,
    _RECORD_HEADER_BYTES,
)


struct SnapshotInventoryProjection(Movable):
    var _bytes: List[UInt8]
    var _sha256: String

    def __init__(out self, var bytes: List[UInt8], sha256: String):
        self._bytes = bytes^
        self._sha256 = sha256

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()

    def sha256(self) -> String:
        return self._sha256


def _projection(
    var bytes: List[UInt8],
) raises OperationFailure -> SnapshotInventoryProjection:
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise _io("snapshot_inventory_digest_failed")
    return SnapshotInventoryProjection(bytes^, digest)


def _append_dimensions(mut bytes: List[UInt8], dimensions: List[UInt64]):
    _append_ascii(bytes, "[")
    for axis in range(len(dimensions)):
        if axis != 0:
            _append_ascii(bytes, ",")
        _append_json_string(bytes, String(dimensions[axis]))
    _append_ascii(bytes, "]")


def parameter_inventory(
    model: ModelConfiguration,
) raises OperationFailure -> SnapshotInventoryProjection:
    """Project the existing five-field descriptors in GRAPH generation order, not wire order."""
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    try:
        var plan = ParameterShapePlan(model)
        for ordinal in range(Int(plan.descriptor_count())):
            var descriptor = plan.descriptor_at(Int64(ordinal))
            if ordinal != 0:
                _append_ascii(bytes, ",")
            _append_ascii(bytes, '{"block_ordinal":')
            if descriptor.has_block_ordinal():
                _append_json_string(bytes, String(descriptor.block_ordinal()))
            else:
                _append_ascii(bytes, "null")
            _append_ascii(bytes, ',"graph_role":')
            _append_json_string(bytes, descriptor.graph_role().identifier())
            _append_ascii(bytes, ',"kind":')
            _append_json_string(bytes, descriptor.kind().identifier())
            _append_ascii(bytes, ',"name":')
            _append_json_string(bytes, descriptor.canonical_name())
            _append_ascii(bytes, ',"shape":')
            _append_dimensions(bytes, descriptor.shape().dimensions())
            _append_ascii(bytes, "}")
    except _:
        raise _usage("invalid_parameter_inventory_model")
    _append_ascii(bytes, "]")
    return _projection(bytes^)


def payload_inventory(
    bytes: List[UInt8], reference: ArtifactReference, budget: ResourceBudget
) raises OperationFailure -> SnapshotInventoryProjection:
    """Derive exact physical rows only after full SHA, padding, CRC, ordering and EOF admission."""
    if (
        reference.contract_id() != "kamerton:tensorpack:1.0"
        or reference.media_type() != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _usage("snapshot_payload_contract_or_media_mismatch")
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _usage("invalid_snapshot_payload_count")
    if UInt64(len(bytes)) != count:
        raise _io("snapshot_payload_count_mismatch")
    var records: List[TensorRecord]
    try:
        records = read_tensor_pack(bytes, reference.sha256(), budget).records()
    except _:
        raise _io("invalid_snapshot_tensorpack")
    var projection = List[UInt8]()
    var offset = UInt64(_FILE_HEADER_BYTES)
    _append_ascii(projection, "[")
    try:
        for index in range(len(records)):
            var record = records[index].copy()
            var dimensions = record.shape()
            var name = record.name()
            var payload_bytes = UInt64(len(record.payload()))
            offset = _checked_add_typed(offset, UInt64(_RECORD_HEADER_BYTES))
            offset = _checked_add_typed(offset, UInt64(len(dimensions)) * 8)
            offset = _checked_add_typed(offset, UInt64(len(name.as_bytes())))
            offset = _checked_add_typed(offset, _padding_for(offset))
            if index != 0:
                _append_ascii(projection, ",")
            _append_ascii(projection, '{"dtype_code":')
            _append_ascii(
                projection,
                String(_element_data_type_code(record.element_data_type())),
            )
            _append_ascii(projection, ',"name":')
            _append_json_string(projection, name)
            _append_ascii(projection, ',"payload_byte_count":')
            _append_json_string(projection, String(payload_bytes))
            _append_ascii(projection, ',"payload_offset_bytes":')
            _append_json_string(projection, String(offset))
            _append_ascii(projection, ',"shape_dimensions":')
            _append_dimensions(projection, dimensions)
            _append_ascii(projection, "}")
            offset = _checked_add_typed(offset, payload_bytes)
    except _:
        raise _io("snapshot_inventory_extent_or_dtype_invalid")
    if offset != count:
        raise _io("snapshot_inventory_eof_mismatch")
    _append_ascii(projection, "]")
    return _projection(projection^)


def _append_content_identity(
    mut bytes: List[UInt8], reference: ArtifactReference
):
    # This is the declared five-field path-free projection, not a request ArtifactReference.
    _append_ascii(bytes, '{"byte_count":')
    _append_json_string(bytes, reference.byte_count())
    _append_ascii(bytes, ',"contract_id":')
    _append_json_string(bytes, reference.contract_id())
    _append_ascii(bytes, ',"media_type":')
    _append_json_string(bytes, reference.media_type())
    _append_ascii(bytes, ',"name":')
    _append_json_string(bytes, reference.name())
    _append_ascii(bytes, ',"sha256":')
    _append_json_string(bytes, reference.sha256())
    _append_ascii(bytes, "}")


def require_gradient_inventory(
    model: ModelConfiguration,
    bytes: List[UInt8],
    reference: ArtifactReference,
    budget: ResourceBudget,
) raises OperationFailure:
    """A gradient payload is the complete FP32 primary inventory, never a partial/mixed cache."""
    var records: List[TensorRecord]
    try:
        records = read_tensor_pack(bytes, reference.sha256(), budget).records()
    except _:
        raise _io("invalid_gradient_snapshot_tensorpack")
    var plan: ParameterShapePlan
    try:
        plan = ParameterShapePlan(model)
    except _:
        raise _usage("invalid_gradient_snapshot_model")
    if len(records) != Int(plan.descriptor_count()):
        raise _usage("gradient_snapshot_count_mismatch")
    for ordinal in range(Int(plan.descriptor_count())):
        var name: String
        var shape: List[UInt64]
        try:
            var descriptor = plan.descriptor_at(Int64(ordinal))
            name = descriptor.canonical_name()
            shape = descriptor.shape().dimensions()
        except _:
            raise _usage("invalid_gradient_snapshot_descriptor")
        var found = False
        for index in range(len(records)):
            if records[index].name() == name:
                if (
                    records[index].element_data_type().identifier() != "fp32"
                    or records[index].shape() != shape
                ):
                    raise _usage("gradient_snapshot_dtype_or_shape_mismatch")
                found = True
        if not found:
            raise _usage("gradient_snapshot_name_mismatch")
