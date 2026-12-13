"""Authenticated optimizer-state state record admission."""

from std.collections import (
    Dict,
    List,
)
from kamerton_mojo.configuration import (
    OptimizerConfiguration,
    OptimizerVariant,
    ParameterShapePlan,
    ParameterShapeDescriptor,
)
from kamerton_mojo.configuration.canonical_json import _insertion_sort
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorage,
    OptimizerMomentStorageKind,
    OptimizerParameterMomentState,
    OptimizerState,
    UpdateCohortAgeState,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _checked_add,
    _checked_multiply,
    _descriptor,
    _shape,
    _scale_count,
    _uses_blockwise_q8,
)
from kamerton_mojo.optimizer.q8.q8_codec import (
    _validate_q8,
)
from kamerton_mojo.tensorpack import (
    read_tensor_pack,
    ResourceBudget,
    TensorPack,
    TensorRecord,
)
from kamerton_mojo.tensorpack.records import _name_less
from kamerton_mojo.tensorpack.wire import (
    _FILE_HEADER_BYTES,
    _RECORD_HEADER_BYTES,
    _padding_for,
)
from kamerton_mojo.optimizer.state_support.state_descriptor_admission import (
    _PayloadIdentity,
)


comptime _FP32_EXPONENT_MASK = UInt32(0x7F800000)


comptime _FP32_SIGN_MASK = UInt32(0x80000000)


comptime _FP32_MAGNITUDE_MASK = UInt32(0x7FFFFFFF)


comptime _FP32_POSITIVE_ONE_BITS = UInt32(0x3F800000)


def _expected_record_count(
    plan: ParameterShapePlan, variant: OptimizerVariant
) raises OptimizerStateError -> UInt64:
    var total = UInt64(3)
    for index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(index))
        total = _checked_add(
            total,
            UInt64(4) if _uses_blockwise_q8(variant, descriptor) else UInt64(2),
        )
    return total


def _read_u32_bits(payload: List[UInt8]) -> List[UInt32]:
    var values = List[UInt32](capacity=len(payload) // 4)
    for offset in range(0, len(payload), 4):
        values.append(
            UInt32(payload[offset])
            | (UInt32(payload[offset + 1]) << UInt32(8))
            | (UInt32(payload[offset + 2]) << UInt32(16))
            | (UInt32(payload[offset + 3]) << UInt32(24))
        )
    return values^


def _read_u64_value(payload: List[UInt8]) -> UInt64:
    var value = UInt64(0)
    for index in range(8):
        value |= UInt64(payload[index]) << UInt64(index * 8)
    return value


def _record_index(
    indices: Dict[String, Int], name: String
) raises OptimizerStateError -> Int:
    if name not in indices:
        raise OptimizerStateError.state_inventory_mismatch
    try:
        return indices[name]
    except _:
        raise OptimizerStateError.state_inventory_mismatch


def _fp32_record_bits(
    records: List[TensorRecord],
    indices: Dict[String, Int],
    name: String,
    expected_shape: List[UInt64],
    second_moment: Bool,
    cohort_product: Bool,
) raises OptimizerStateError -> List[UInt32]:
    var index = _record_index(indices, name)
    var record: TensorRecord
    try:
        record = records[index].copy()
    except _:
        raise OptimizerStateError.invalid_state_tensorpack
    if (
        record.element_data_type().identifier() != "fp32"
        or record.shape() != expected_shape
    ):
        raise OptimizerStateError.state_inventory_mismatch
    var values = _read_u32_bits(record.payload())
    for bits in values:
        if (bits & _FP32_EXPONENT_MASK) == _FP32_EXPONENT_MASK:
            raise OptimizerStateError.nonfinite_state_value
        if (
            second_moment
            and (bits & _FP32_SIGN_MASK) != 0
            and (bits & _FP32_MAGNITUDE_MASK) != 0
        ):
            raise OptimizerStateError.invalid_state_value
        if cohort_product and (
            (bits & _FP32_SIGN_MASK) != 0 or bits > _FP32_POSITIVE_ONE_BITS
        ):
            raise OptimizerStateError.invalid_state_value
    return values^


def _q8_record_storage(
    records: List[TensorRecord],
    indices: Dict[String, Int],
    prefix: String,
    shape: List[UInt64],
    kind: OptimizerMomentKind,
) raises OptimizerStateError -> OptimizerMomentStorage:
    var index = _record_index(indices, prefix + ".moment_code")
    var record: TensorRecord
    try:
        record = records[index].copy()
    except _:
        raise OptimizerStateError.state_inventory_mismatch
    if (
        record.element_data_type().identifier() != "uint8"
        or record.shape() != shape
    ):
        raise OptimizerStateError.state_inventory_mismatch
    var codes = record.payload()
    var scale_shape: List[UInt64] = [_scale_count(UInt64(len(codes)))]
    var scales = _fp32_record_bits(
        records, indices, prefix + ".moment_scale", scale_shape, True, False
    )
    _validate_q8(codes, scales, UInt64(len(codes)), kind)
    # Stored bytes are authoritative: no decode/reencode fixed-point admission.
    var empty = List[UInt32]()
    return OptimizerMomentStorage(
        OptimizerMomentStorageKind.blockwise_q8, kind, empty^, codes^, scales^
    )


def _parameter_state_from_records(
    variant: OptimizerVariant,
    var descriptor: ParameterShapeDescriptor,
    records: List[TensorRecord],
    indices: Dict[String, Int],
) raises OptimizerStateError -> OptimizerParameterMomentState:
    var dimensions = _shape(descriptor).dimensions()
    var prefix = descriptor.canonical_name()
    if _uses_blockwise_q8(variant, descriptor):
        var first = _q8_record_storage(
            records,
            indices,
            prefix + ".first_moment",
            dimensions,
            OptimizerMomentKind.first,
        )
        var second = _q8_record_storage(
            records,
            indices,
            prefix + ".second_moment",
            dimensions,
            OptimizerMomentKind.second,
        )
        return OptimizerParameterMomentState(descriptor^, first^, second^)
    var first_bits = _fp32_record_bits(
        records,
        indices,
        prefix + ".first_moment",
        dimensions,
        False,
        False,
    )
    var second_bits = _fp32_record_bits(
        records,
        indices,
        prefix + ".second_moment",
        dimensions,
        True,
        False,
    )
    var empty_first_codes = List[UInt8]()
    var empty_first_scales = List[UInt32]()
    var empty_second_codes = List[UInt8]()
    var empty_second_scales = List[UInt32]()
    var first = OptimizerMomentStorage(
        OptimizerMomentStorageKind.fp32,
        OptimizerMomentKind.first,
        first_bits^,
        empty_first_codes^,
        empty_first_scales^,
    )
    var second = OptimizerMomentStorage(
        OptimizerMomentStorageKind.fp32,
        OptimizerMomentKind.second,
        second_bits^,
        empty_second_codes^,
        empty_second_scales^,
    )
    return OptimizerParameterMomentState(descriptor^, first^, second^)


def _state_from_records(
    plan: ParameterShapePlan,
    optimizer_configuration: OptimizerConfiguration,
    generation: String,
    cohort_count: UInt64,
    records: List[TensorRecord],
) raises OptimizerStateError -> OptimizerState:
    var expected_record_count = _expected_record_count(
        plan, optimizer_configuration.optimizer_variant()
    )
    if UInt64(len(records)) != expected_record_count:
        raise OptimizerStateError.state_inventory_mismatch
    var indices = Dict[String, Int]()
    for index in range(len(records)):
        var name = records[index].name()
        if name in indices:
            raise OptimizerStateError.state_inventory_mismatch
        indices[name] = index

    var parameter_states = List[OptimizerParameterMomentState](
        capacity=Int(plan.descriptor_count())
    )
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        parameter_states.append(
            _parameter_state_from_records(
                optimizer_configuration.optimizer_variant(),
                descriptor^,
                records,
                indices,
            )
        )

    var product_shape: List[UInt64] = [cohort_count]
    var first_products = _fp32_record_bits(
        records,
        indices,
        "optimizer_state.first_beta_product",
        product_shape,
        False,
        True,
    )
    var second_products = _fp32_record_bits(
        records,
        indices,
        "optimizer_state.second_beta_product",
        product_shape,
        False,
        True,
    )
    var update_index = _record_index(indices, "optimizer_state.update_count")
    var update_record: TensorRecord
    try:
        update_record = records[update_index].copy()
    except _:
        raise OptimizerStateError.invalid_state_tensorpack
    if (
        update_record.element_data_type().identifier() != "uint64"
        or len(update_record.shape()) != 0
        or len(update_record.payload()) != 8
    ):
        raise OptimizerStateError.state_inventory_mismatch
    var update_count = _read_u64_value(update_record.payload())
    var ages = UpdateCohortAgeState(
        first_products^, second_products^, update_count
    )
    return OptimizerState(
        optimizer_configuration.optimizer_variant(),
        parameter_states^,
        ages^,
        generation,
    )


@fieldwise_init
struct _StateRecordLayout(ImplicitlyCopyable):
    var name: String
    var rank: UInt64
    var payload_bytes: UInt64


def _append_parameter_layouts(
    descriptor: ParameterShapeDescriptor,
    variant: OptimizerVariant,
    mut entries: List[_StateRecordLayout],
) raises OptimizerStateError:
    var shape = _shape(descriptor)
    var rank = UInt64(len(shape.dimensions()))
    var element_count = shape.checked_element_count()
    var use_q8 = _uses_blockwise_q8(variant, descriptor)
    for moment_suffix in [String(".first_moment"), String(".second_moment")]:
        var base = descriptor.canonical_name() + moment_suffix
        if use_q8:
            var scale_bytes = _checked_multiply(
                _scale_count(element_count), UInt64(4)
            )
            entries.append(
                _StateRecordLayout(base + ".moment_code", rank, element_count)
            )
            entries.append(
                _StateRecordLayout(
                    base + ".moment_scale", UInt64(1), scale_bytes
                )
            )
        else:
            entries.append(
                _StateRecordLayout(
                    base, rank, _checked_multiply(element_count, UInt64(4))
                )
            )


def _layout_name_less(
    left: _StateRecordLayout, right: _StateRecordLayout
) -> Bool:
    return _name_less(left.name, right.name)


def _state_resource_budget(
    plan: ParameterShapePlan, cohort_count: UInt64, variant: OptimizerVariant
) raises OptimizerStateError -> ResourceBudget:
    """Derive exact TensorPack byte and record ceilings from the authenticated parameter plan.

    Allowed optimizer-state size scales with the admitted model's ParameterShapePlan
    and refuses any container exceeding TensorPack's Int.MAX addressable byte bound.
    """
    var expected_count = _expected_record_count(plan, variant)
    if expected_count > UInt64(UInt32.MAX) or expected_count > UInt64(Int.MAX):
        raise OptimizerStateError.extent_unrepresentable
    var entries = List[_StateRecordLayout](capacity=Int(expected_count))
    for parameter_index in range(Int(plan.descriptor_count())):
        _append_parameter_layouts(
            _descriptor(plan, Int64(parameter_index)), variant, entries
        )
    var product_bytes = _checked_multiply(cohort_count, UInt64(4))
    entries.append(
        _StateRecordLayout(
            "optimizer_state.first_beta_product", UInt64(1), product_bytes
        )
    )
    entries.append(
        _StateRecordLayout(
            "optimizer_state.second_beta_product", UInt64(1), product_bytes
        )
    )
    entries.append(
        _StateRecordLayout("optimizer_state.update_count", UInt64(0), UInt64(8))
    )
    _insertion_sort[_StateRecordLayout, _layout_name_less](entries)
    var file_bytes = UInt64(_FILE_HEADER_BYTES)
    var payload_bytes = UInt64(0)
    for index in range(len(entries)):
        ref entry = entries[index]
        file_bytes = _checked_add(file_bytes, UInt64(_RECORD_HEADER_BYTES))
        file_bytes = _checked_add(
            file_bytes, _checked_multiply(entry.rank, UInt64(8))
        )
        file_bytes = _checked_add(
            file_bytes, UInt64(len(entry.name.as_bytes()))
        )
        file_bytes = _checked_add(file_bytes, _padding_for(file_bytes))
        file_bytes = _checked_add(file_bytes, entry.payload_bytes)
        payload_bytes = _checked_add(payload_bytes, entry.payload_bytes)
    if file_bytes > UInt64(Int.MAX):
        raise OptimizerStateError.payload_extent_out_of_bounds
    return ResourceBudget(file_bytes, UInt32(expected_count), payload_bytes)


def _decode_state_tensorpack(
    plan: ParameterShapePlan,
    optimizer_configuration: OptimizerConfiguration,
    generation: String,
    cohort_count: UInt64,
    bytes: List[UInt8],
    identity: _PayloadIdentity,
) raises OptimizerStateError -> OptimizerState:
    var budget = _state_resource_budget(
        plan, cohort_count, optimizer_configuration.optimizer_variant()
    )
    if identity.byte_count > budget.maximum_file_bytes:
        raise OptimizerStateError.payload_extent_out_of_bounds
    if UInt64(len(bytes)) != identity.byte_count:
        raise OptimizerStateError.state_tensorpack_byte_count_mismatch
    var pack: TensorPack
    try:
        pack = read_tensor_pack(bytes, identity.sha256, budget)
    except _:
        raise OptimizerStateError.invalid_state_tensorpack
    var records: List[TensorRecord]
    try:
        records = pack.records()
    except _:
        raise OptimizerStateError.invalid_state_tensorpack
    return _state_from_records(
        plan,
        optimizer_configuration,
        generation,
        cohort_count,
        records,
    )
