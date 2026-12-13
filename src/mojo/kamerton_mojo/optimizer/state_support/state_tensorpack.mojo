"""Exact optimizer TensorPack projection shared by fresh init and persisted state."""

from std.collections import List

from kamerton_mojo.configuration import ParameterShapePlan
from kamerton_mojo.cryptography import _u32_list_le_bytes
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorage,
    OptimizerMomentStorageKind,
    OptimizerState,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _descriptor,
    _shape,
    _scale_count,
    _uses_blockwise_q8,
)
from kamerton_mojo.optimizer.state_support.state_record_admission import (
    _expected_record_count,
    _state_resource_budget,
    _FP32_EXPONENT_MASK,
    _FP32_MAGNITUDE_MASK,
    _FP32_POSITIVE_ONE_BITS,
    _FP32_SIGN_MASK,
)
from kamerton_mojo.optimizer.q8.q8_codec import _validate_q8
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorPackError,
    TensorRecord,
    write_tensor_pack,
)


def _data_type(
    identifier: String,
) raises OptimizerStateError -> ElementDataType:
    try:
        return ElementDataType.from_identifier(identifier)
    except _:
        raise OptimizerStateError.state_inventory_mismatch


def _payload(values: List[UInt32]) -> List[UInt8]:
    return _u32_list_le_bytes(values)


def _update_count_payload(value: UInt64) -> List[UInt8]:
    var output = List[UInt8](capacity=8)
    for index in range(8):
        output.append(UInt8(value >> UInt64(index * 8)))
    return output^


def _record(
    name: String,
    data_type: ElementDataType,
    shape: List[UInt64],
    payload: List[UInt8],
) raises OptimizerStateError -> TensorRecord:
    try:
        return TensorRecord(name, data_type, shape, payload)
    except _:
        raise OptimizerStateError.state_inventory_mismatch


def _validate_bits(
    values: List[UInt32],
    expected_count: UInt64,
    second_moment: Bool,
    cohort_product: Bool,
) raises OptimizerStateError:
    if UInt64(len(values)) != expected_count:
        raise OptimizerStateError.state_inventory_mismatch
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


def _parameter_records(
    plan: ParameterShapePlan,
    candidate: OptimizerState,
    fp32: ElementDataType,
    mut records: List[TensorRecord],
) raises OptimizerStateError:
    _validate_state(plan, candidate.cohort_count(), candidate)
    for parameter_index in range(Int(plan.descriptor_count())):
        var logical_index = UInt64(parameter_index)
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var shape = _shape(descriptor)
        var dimensions = shape.dimensions()
        if (
            candidate.parameter_name_at(logical_index)
            != descriptor.canonical_name()
            or candidate.parameter_shape_at(logical_index) != dimensions
        ):
            raise OptimizerStateError.state_inventory_mismatch
        for moment_index in range(2):
            var moment_kind = (
                OptimizerMomentKind.first if moment_index
                == 0 else OptimizerMomentKind.second
            )
            if _uses_blockwise_q8(candidate.optimizer_variant(), descriptor):
                var codes = candidate.moment_q8_codes_at(
                    logical_index, moment_kind
                )
                var scales = candidate.moment_q8_scale_bits_at(
                    logical_index, moment_kind
                )
                var prefix = descriptor.canonical_name() + (
                    ".second_moment" if moment_index == 1 else ".first_moment"
                )
                records.append(
                    _record(
                        prefix + ".moment_code",
                        _data_type("uint8"),
                        dimensions,
                        codes,
                    )
                )
                var scale_shape: List[UInt64] = [
                    _scale_count(shape.checked_element_count())
                ]
                records.append(
                    _record(
                        prefix + ".moment_scale",
                        fp32,
                        scale_shape,
                        _payload(scales),
                    )
                )
                continue
            if (
                candidate.moment_storage_kind_at(logical_index, moment_kind)
                != OptimizerMomentStorageKind.fp32
            ):
                raise OptimizerStateError.state_representation_mismatch
            var values = candidate.moment_fp32_bits_at(
                logical_index, moment_kind
            )
            var is_second = moment_kind == OptimizerMomentKind.second
            _validate_bits(
                values,
                shape.checked_element_count(),
                is_second,
                False,
            )
            records.append(
                _record(
                    descriptor.canonical_name()
                    + (".second_moment" if is_second else ".first_moment"),
                    fp32,
                    dimensions,
                    _payload(values),
                )
            )


def _age_records(
    cohort_count: UInt64,
    candidate: OptimizerState,
    fp32: ElementDataType,
    uint64: ElementDataType,
    mut records: List[TensorRecord],
) raises OptimizerStateError:
    if candidate.cohort_count() != cohort_count:
        raise OptimizerStateError.state_inventory_mismatch
    var first = List[UInt32](capacity=Int(cohort_count))
    var second = List[UInt32](capacity=Int(cohort_count))
    for cohort_ordinal in range(Int(cohort_count)):
        first.append(
            candidate.cohort_product_bits_at(
                OptimizerMomentKind.first, UInt64(cohort_ordinal)
            )
        )
        second.append(
            candidate.cohort_product_bits_at(
                OptimizerMomentKind.second, UInt64(cohort_ordinal)
            )
        )
    _validate_bits(first, cohort_count, False, True)
    _validate_bits(second, cohort_count, False, True)
    var product_shape: List[UInt64] = [cohort_count]
    records.append(
        _record(
            "optimizer_state.first_beta_product",
            fp32,
            product_shape,
            _payload(first),
        )
    )
    records.append(
        _record(
            "optimizer_state.second_beta_product",
            fp32,
            product_shape,
            _payload(second),
        )
    )
    var scalar_shape = List[UInt64]()
    records.append(
        _record(
            "optimizer_state.update_count",
            uint64,
            scalar_shape,
            _update_count_payload(candidate.update_count()),
        )
    )


def _state_records(
    plan: ParameterShapePlan,
    cohort_count: UInt64,
    candidate: OptimizerState,
) raises OptimizerStateError -> List[TensorRecord]:
    var expected_record_count = _expected_record_count(
        plan, candidate.optimizer_variant()
    )
    if expected_record_count > UInt64(UInt32.MAX):
        raise OptimizerStateError.extent_unrepresentable
    var records = List[TensorRecord](capacity=Int(expected_record_count))
    var fp32 = _data_type("fp32")
    var uint64 = _data_type("uint64")
    _parameter_records(plan, candidate, fp32, records)
    _age_records(cohort_count, candidate, fp32, uint64, records)
    if UInt64(len(records)) != expected_record_count:
        raise OptimizerStateError.state_inventory_mismatch
    return records^


def _require_state_inventory(
    plan: ParameterShapePlan,
    cohort_count: UInt64,
    candidate: OptimizerState,
) raises OptimizerStateError:
    if candidate.parameter_state_count() != UInt64(plan.descriptor_count()):
        raise OptimizerStateError.state_inventory_mismatch
    if candidate.cohort_count() != cohort_count:
        raise OptimizerStateError.state_inventory_mismatch
    if len(candidate._cohort_ages._second_beta_product_bits) != Int(
        cohort_count
    ):
        raise OptimizerStateError.state_inventory_mismatch


def _validate_moment_storage(
    storage: OptimizerMomentStorage,
    use_q8: Bool,
    element_count: UInt64,
    moment_kind: OptimizerMomentKind,
    is_second: Bool,
) raises OptimizerStateError:
    if use_q8:
        if storage.storage_kind() != OptimizerMomentStorageKind.blockwise_q8:
            raise OptimizerStateError.state_representation_mismatch
        _validate_q8(
            storage._q8_codes,
            storage._q8_scale_bits,
            element_count,
            moment_kind,
        )
        return
    if storage.storage_kind() != OptimizerMomentStorageKind.fp32:
        raise OptimizerStateError.state_representation_mismatch
    # The same bit-domain validator serves persistence and live transitions.
    _validate_bits(
        storage._fp32_bits,
        element_count,
        is_second,
        False,
    )


def _validate_state(
    plan: ParameterShapePlan,
    cohort_count: UInt64,
    candidate: OptimizerState,
) raises OptimizerStateError:
    """Validate live moments and cohort ages without constructing artifact records or bytes."""
    _require_state_inventory(plan, cohort_count, candidate)
    for parameter_index in range(Int(plan.descriptor_count())):
        var logical_index = UInt64(parameter_index)
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var shape = _shape(descriptor)
        var element_count = shape.checked_element_count()
        var use_q8 = _uses_blockwise_q8(
            candidate.optimizer_variant(), descriptor
        )
        if (
            candidate.parameter_name_at(logical_index)
            != descriptor.canonical_name()
            or candidate.parameter_shape_at(logical_index) != shape.dimensions()
        ):
            raise OptimizerStateError.state_inventory_mismatch
        ref parameter_state = candidate._parameter_states[parameter_index]
        _validate_moment_storage(
            parameter_state._first_moment,
            use_q8,
            element_count,
            OptimizerMomentKind.first,
            False,
        )
        _validate_moment_storage(
            parameter_state._second_moment,
            use_q8,
            element_count,
            OptimizerMomentKind.second,
            True,
        )
    _validate_bits(
        candidate._cohort_ages._first_beta_product_bits,
        cohort_count,
        False,
        True,
    )
    _validate_bits(
        candidate._cohort_ages._second_beta_product_bits,
        cohort_count,
        False,
        True,
    )
    _ = _state_resource_budget(
        plan, cohort_count, candidate.optimizer_variant()
    )


def _encode_state_tensorpack(
    plan: ParameterShapePlan,
    cohort_count: UInt64,
    candidate: OptimizerState,
) raises OptimizerStateError -> List[UInt8]:
    var budget = _state_resource_budget(
        plan, cohort_count, candidate.optimizer_variant()
    )
    var records = _state_records(plan, cohort_count, candidate)
    try:
        return write_tensor_pack(records, budget)
    except error:
        if (
            error == TensorPackError.file_resource_budget_exceeded
            or error == TensorPackError.payload_resource_budget_exceeded
        ):
            raise OptimizerStateError.payload_extent_out_of_bounds
        if error == TensorPackError.encoded_buffer_allocation_failed:
            raise OptimizerStateError.allocation_failed
        raise OptimizerStateError.state_inventory_mismatch
