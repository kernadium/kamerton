"""Authenticated atomic engine parameter-state loading."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_mojo.cryptography import _append_u32_le
from kamerton_mojo.data_type import (
    ElementDataType,
    TensorView,
    checked_add_u64,
    checked_multiply_u64,
)
from kamerton_mojo.engine.activation_cache_identity import (
    _is_parameter_generation_id,
)
from kamerton_mojo.engine.errors import (
    EngineStateError,
    ParameterInitializationError,
)
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from kamerton_mojo.tensorpack import (
    hash_tensor_pack,
    read_tensor_pack,
    ResourceBudget,
    TensorPack,
    TensorPackError,
    TensorRecord,
    write_tensor_pack,
)
from kamerton_mojo.tensorpack.wire import (
    _FILE_HEADER_BYTES,
    _PAYLOAD_ALIGNMENT,
    _RECORD_HEADER_BYTES,
)


struct EngineStateArtifact(Movable):
    """Authenticated identity of one canonical parameter checkpoint."""

    var _byte_count: UInt64
    var _sha256: String
    var _parameter_generation_id: String
    var _parameter_fingerprint_sha256: String

    def __init__(
        out self,
        byte_count: UInt64,
        sha256: String,
        parameter_generation_id: String,
        parameter_fingerprint_sha256: String,
    ) raises EngineStateError:
        if (
            not _is_parameter_generation_id(sha256)
            or not _is_parameter_generation_id(parameter_generation_id)
            or not _is_parameter_generation_id(parameter_fingerprint_sha256)
        ):
            raise EngineStateError.invalid_state_artifact
        self._byte_count = byte_count
        self._sha256 = sha256
        self._parameter_generation_id = parameter_generation_id
        self._parameter_fingerprint_sha256 = parameter_fingerprint_sha256

    def copy(self) raises EngineStateError -> Self:
        return Self(
            self._byte_count,
            self._sha256,
            self._parameter_generation_id,
            self._parameter_fingerprint_sha256,
        )

    def byte_count(self) -> UInt64:
        return self._byte_count

    def sha256(self) -> String:
        return self._sha256

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def parameter_fingerprint_sha256(self) -> String:
        return self._parameter_fingerprint_sha256


struct EngineStateDump(Movable):
    """One complete canonical state projection and its authenticated identity."""

    var _bytes: List[UInt8]
    var _artifact: EngineStateArtifact

    def __init__(
        out self,
        var bytes: List[UInt8],
        var artifact: EngineStateArtifact,
    ) raises EngineStateError:
        if UInt64(len(bytes)) != artifact.byte_count():
            raise EngineStateError.invalid_state_artifact
        var identity: String
        try:
            identity = hash_tensor_pack(bytes)
        except error:
            raise _map_tensorpack_error(error)
        if identity != artifact.sha256():
            raise EngineStateError.invalid_state_artifact
        self._bytes = bytes^
        self._artifact = artifact^

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()

    def artifact(self) raises EngineStateError -> EngineStateArtifact:
        return self._artifact.copy()


def _checked_add(left: UInt64, right: UInt64) raises EngineStateError -> UInt64:
    return checked_add_u64(
        left, right, EngineStateError.state_resource_overflow
    )


def _checked_multiply(
    left: UInt64, right: UInt64
) raises EngineStateError -> UInt64:
    return checked_multiply_u64(
        left, right, EngineStateError.state_resource_overflow
    )


def _parameter_plan(
    model_configuration: ModelConfiguration,
) raises EngineStateError -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model_configuration)
    except _:
        raise EngineStateError.parameter_inventory_mismatch


def _descriptor(
    plan: ParameterShapePlan, parameter_index: Int64
) raises EngineStateError -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(parameter_index)
    except _:
        raise EngineStateError.parameter_inventory_mismatch


def _engine_state_resource_budget(
    plan: ParameterShapePlan,
) raises EngineStateError -> ResourceBudget:
    var parameter_count = plan.descriptor_count()
    if parameter_count < 0 or UInt64(parameter_count) > UInt64(UInt32.MAX):
        raise EngineStateError.state_resource_overflow
    var file_bytes = UInt64(_FILE_HEADER_BYTES)
    var payload_bytes = UInt64(0)
    for parameter_index in range(Int(parameter_count)):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var shape: TensorShape
        try:
            shape = descriptor.shape()
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        var record_payload = _checked_multiply(
            shape.checked_element_count(), UInt64(4)
        )
        payload_bytes = _checked_add(payload_bytes, record_payload)
        file_bytes = _checked_add(file_bytes, UInt64(_RECORD_HEADER_BYTES))
        file_bytes = _checked_add(
            file_bytes,
            _checked_multiply(UInt64(len(shape.dimensions())), UInt64(8)),
        )
        file_bytes = _checked_add(
            file_bytes, UInt64(len(descriptor.canonical_name().as_bytes()))
        )
        file_bytes = _checked_add(
            file_bytes, UInt64(_PAYLOAD_ALIGNMENT) - UInt64(1)
        )
        file_bytes = _checked_add(file_bytes, record_payload)
    return ResourceBudget(
        file_bytes,
        UInt32(parameter_count),
        payload_bytes,
    )


def _fp32_data_type() raises EngineStateError -> ElementDataType:
    try:
        return ElementDataType.from_identifier("fp32")
    except _:
        raise EngineStateError.parameter_materialization


def _decode_fp32_record(
    var descriptor: ParameterShapeDescriptor,
    record: TensorRecord,
) raises EngineStateError -> ParameterRegistryEntry:
    var expected_dimensions: List[UInt64]
    var shape: TensorShape
    try:
        shape = descriptor.shape()
        expected_dimensions = shape.dimensions()
    except _:
        raise EngineStateError.parameter_inventory_mismatch
    if (
        record.element_data_type().identifier() != "fp32"
        or record.shape() != expected_dimensions
    ):
        raise EngineStateError.parameter_inventory_mismatch
    var payload = record.payload()
    var storage = List[UInt64](capacity=Int(record.element_count()))
    for element_index in range(Int(record.element_count())):
        var offset = element_index * 4
        storage.append(
            UInt64(payload[offset])
            | (UInt64(payload[offset + 1]) << UInt64(8))
            | (UInt64(payload[offset + 2]) << UInt64(16))
            | (UInt64(payload[offset + 3]) << UInt64(24))
        )
    var fp32 = _fp32_data_type()
    var view: TensorView
    try:
        view = TensorView.contiguous(storage^, shape.dimensions(), fp32)
    except _:
        raise EngineStateError.parameter_materialization
    try:
        return ParameterRegistryEntry(descriptor^, view^)
    except error:
        if error == ParameterInitializationError.non_finite_value:
            raise EngineStateError.non_finite
        raise EngineStateError.parameter_materialization


def _matching_record(
    records: List[TensorRecord], canonical_name: String
) raises EngineStateError -> TensorRecord:
    for record_index in range(len(records)):
        if records[record_index].name() == canonical_name:
            try:
                return records[record_index].copy()
            except error:
                raise _map_tensorpack_error(error)
    raise EngineStateError.parameter_inventory_mismatch


def _registry_from_tensor_pack(
    plan: ParameterShapePlan, pack: TensorPack
) raises EngineStateError -> ParameterRegistry:
    var records: List[TensorRecord]
    try:
        records = pack.records()
    except error:
        raise _map_tensorpack_error(error)
    if Int64(len(records)) != plan.descriptor_count():
        raise EngineStateError.parameter_inventory_mismatch
    var entries = List[ParameterRegistryEntry](capacity=len(records))
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var record = _matching_record(records, descriptor.canonical_name())
        entries.append(_decode_fp32_record(descriptor^, record))
    try:
        return ParameterRegistry(entries^)
    except _:
        raise EngineStateError.parameter_materialization


def _map_tensorpack_record_error(error: TensorPackError) -> EngineStateError:
    if error == TensorPackError.invalid_tensor_record:
        return EngineStateError.invalid_tensor_record
    if error == TensorPackError.invalid_tensor_pack_order:
        return EngineStateError.invalid_tensor_pack_order
    if error == TensorPackError.tensor_not_found:
        return EngineStateError.tensor_not_found
    return EngineStateError.invalid_encode_request


def _map_tensorpack_error(error: TensorPackError) -> EngineStateError:
    if error == TensorPackError.invalid_format:
        return EngineStateError.invalid_format
    if error == TensorPackError.invalid_expected_sha256:
        return EngineStateError.invalid_expected_sha256
    if error == TensorPackError.complete_file_sha256_mismatch:
        return EngineStateError.complete_file_sha256_mismatch
    if error == TensorPackError.file_resource_budget_exceeded:
        return EngineStateError.file_resource_budget_exceeded
    if error == TensorPackError.tensor_count_resource_budget_exceeded:
        return EngineStateError.tensor_count_resource_budget_exceeded
    if error == TensorPackError.payload_resource_budget_exceeded:
        return EngineStateError.payload_resource_budget_exceeded
    if error == TensorPackError.encoded_buffer_allocation_failed:
        return EngineStateError.encoded_buffer_allocation_failed
    if error == TensorPackError.decoded_buffer_allocation_failed:
        return EngineStateError.decoded_buffer_allocation_failed
    if error == TensorPackError.hash_buffer_allocation_failed:
        return EngineStateError.hash_buffer_allocation_failed
    return _map_tensorpack_record_error(error)


def _fp32_payload(
    storage_bits: List[UInt64],
) raises EngineStateError -> List[UInt8]:
    var payload = List[UInt8](capacity=len(storage_bits) * 4)
    for wide_bits in storage_bits:
        if wide_bits > UInt64(UInt32.MAX):
            raise EngineStateError.parameter_materialization
        _append_u32_le(payload, UInt32(wide_bits))
    return payload^


def _records_from_engine(
    engine: InitializedEngine,
    plan: ParameterShapePlan,
) raises EngineStateError -> List[TensorRecord]:
    if engine.parameter_count() != UInt64(plan.descriptor_count()):
        raise EngineStateError.parameter_inventory_mismatch
    var fp32 = _fp32_data_type()
    var records = List[TensorRecord](capacity=Int(plan.descriptor_count()))
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var expected_shape: TensorShape
        var name: String
        var shape: List[UInt64]
        var storage_bits: List[UInt64]
        try:
            expected_shape = descriptor.shape()
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        try:
            name = engine.parameter_name_at(UInt64(parameter_index))
            shape = engine.parameter_shape_at(UInt64(parameter_index))
            storage_bits = engine.parameter_storage_bits_at(
                UInt64(parameter_index)
            )
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        if (
            name != descriptor.canonical_name()
            or shape != expected_shape.dimensions()
        ):
            raise EngineStateError.parameter_inventory_mismatch
        var payload = _fp32_payload(storage_bits)
        try:
            records.append(
                TensorRecord(
                    name,
                    fp32,
                    shape,
                    payload,
                )
            )
        except error:
            raise _map_tensorpack_error(error)
    return records^


def dump_state(
    engine: InitializedEngine,
) raises EngineStateError -> EngineStateDump:
    """Project the complete engine registry into canonical authenticated bytes."""

    var plan = _parameter_plan(engine.model_configuration())
    var budget = _engine_state_resource_budget(plan)
    var records = _records_from_engine(engine, plan)
    var bytes: List[UInt8]
    var identity: String
    try:
        bytes = write_tensor_pack(records, budget)
        identity = hash_tensor_pack(bytes)
    except error:
        raise _map_tensorpack_error(error)
    var artifact = EngineStateArtifact(
        UInt64(len(bytes)),
        identity,
        engine.parameter_generation_id(),
        engine.parameter_fingerprint_sha256(),
    )
    return EngineStateDump(bytes^, artifact^)


def capture_parameters(
    model: ModelConfiguration,
    bytes: List[UInt8],
    expected_byte_count: UInt64,
    expected_sha256: String,
) raises EngineStateError -> InitializedEngine:
    """Authenticate bare graph parameters without initializing, inventing a seed or claiming trained generation."""
    var snapshot = bytes.copy()
    if UInt64(len(snapshot)) != expected_byte_count:
        raise EngineStateError.state_byte_count_mismatch
    var plan = _parameter_plan(model)
    var budget = _engine_state_resource_budget(plan)
    var pack: TensorPack
    try:
        pack = read_tensor_pack(snapshot, expected_sha256, budget)
    except error:
        raise _map_tensorpack_error(error)
    var registry = _registry_from_tensor_pack(plan, pack)
    return InitializedEngine(
        model, Optional[AuthenticatedInitializationInput](), registry^
    )


def load_state(
    mut engine: InitializedEngine,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
) raises EngineStateError:
    """Authenticate and atomically adopt one complete parameter registry.

    Every refusal preserves the live registry and forward authority. Successful
    adoption invalidates cached execution even when the generation is unchanged.
    """

    if UInt64(len(bytes)) != artifact.byte_count():
        raise EngineStateError.state_byte_count_mismatch
    var plan = _parameter_plan(engine.model_configuration())
    var budget = _engine_state_resource_budget(plan)
    var pack: TensorPack
    try:
        pack = read_tensor_pack(
            bytes,
            artifact.sha256(),
            budget,
        )
    except error:
        raise _map_tensorpack_error(error)
    var candidate = _registry_from_tensor_pack(plan, pack)
    if (
        candidate.parameter_fingerprint_sha256()
        != artifact.parameter_fingerprint_sha256()
    ):
        raise EngineStateError.parameter_fingerprint_mismatch
    # PROTOCOL-001: native metadata binds persisted freshness to the complete state;
    # authenticate parameter bytes separately, never replace saved generation by their hash.
    try:
        candidate._adopt_authenticated_generation(
            artifact.parameter_generation_id()
        )
    except _:
        raise EngineStateError.invalid_state_artifact
    engine._adopt_parameter_registry(candidate^)
