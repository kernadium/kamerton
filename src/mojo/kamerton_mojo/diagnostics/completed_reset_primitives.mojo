"""Authentication primitives for completed-reset validation."""

from std.collections import List
from std.math import isfinite
from std.memory import bitcast

from kamerton_mojo.configuration import (
    GraphParameterRole,
    ModelConfiguration,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.diagnostics.completed_reset_types import (
    CompletedResetValidationError,
    CompletedResetValidationRule,
)
from kamerton_mojo.diagnostics.completed_reset_payload_types import (
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetLedgerSnapshot,
    CompletedResetMomentSnapshot,
)
from kamerton_mojo.cryptography import (
    _is_lowercase_sha256,
    _u32_list_le_bytes,
)


comptime _BINARY32_REPRESENTATION = "binary32"
comptime _BLOCKWISE_Q8_REPRESENTATION = "blockwise_q8"
comptime _BLOCKWISE_Q8_BLOCK_SIZE = UInt64(256)
comptime _BLOCKWISE_Q8_ELEMENT_THRESHOLD = UInt64(4096)
comptime _MAXIMUM_RESET_GENERATION = UInt32(30023997)
comptime _FP32_POSITIVE_ONE_BITS = UInt32(0x3F800000)
comptime _FP32_SIGN_MASK = UInt32(0x80000000)
comptime _RESET_SLICE_DOMAIN = "kamerton.neuron-reset-slice/v1"


def _failure(
    rule: CompletedResetValidationRule,
) -> CompletedResetValidationError:
    return CompletedResetValidationError(_rule=rule)


def _hash_bytes(
    bytes: List[UInt8], rule: CompletedResetValidationRule
) raises CompletedResetValidationError -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise _failure(rule)


def _hash_binary32(
    values: List[UInt32], rule: CompletedResetValidationRule
) raises CompletedResetValidationError -> String:
    return _hash_bytes(_u32_list_le_bytes(values), rule)


def _append_text(mut destination: List[UInt8], value: String):
    destination.extend(value.as_bytes())


def _hash_reset_slice(
    parameter_name: String,
    values: List[UInt32],
    rule: CompletedResetValidationRule,
) raises CompletedResetValidationError -> String:
    var bytes = List[UInt8]()
    _append_text(bytes, _RESET_SLICE_DOMAIN)
    bytes.append(0)
    _append_text(bytes, parameter_name)
    bytes.append(0)
    _append_text(bytes, "fp32")
    bytes.append(0)
    _append_text(bytes, String(len(values)))
    bytes.append(0)
    bytes.extend(_u32_list_le_bytes(values))
    return _hash_bytes(bytes, rule)


def _require_binary32_payload(
    payload: CompletedResetBinary32Payload,
    expected_count: UInt64,
    rule: CompletedResetValidationRule,
) raises CompletedResetValidationError:
    if (
        payload.count() != expected_count
        or _hash_binary32(payload.bits(), rule) != payload.sha256()
    ):
        raise _failure(rule)


def _require_byte_payload(
    payload: CompletedResetBytePayload,
    expected_count: UInt64,
    rule: CompletedResetValidationRule,
) raises CompletedResetValidationError:
    if (
        payload.count() != expected_count
        or _hash_bytes(payload.bytes(), rule) != payload.sha256()
    ):
        raise _failure(rule)


def _expected_cohort_count(model: ModelConfiguration) -> UInt64:
    return (
        UInt64(2) * UInt64(model.model_width())
        + UInt64(model.block_count())
        * (UInt64(model.model_width()) + UInt64(model.intermediate_width()))
        + UInt64(model.output_width())
    )


def _intermediate_cohort_ordinal(
    model: ModelConfiguration, block_number: Int32, intermediate_index: Int32
) -> UInt64:
    return (
        UInt64(model.model_width())
        + UInt64(block_number)
        * (UInt64(model.model_width()) + UInt64(model.intermediate_width()))
        + UInt64(model.model_width())
        + UInt64(intermediate_index)
    )


def _expected_representation(
    optimizer_variant_id: String, descriptor: ParameterShapeDescriptor
) raises CompletedResetValidationError -> String:
    var element_count: UInt64
    try:
        element_count = descriptor.shape().checked_element_count()
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    if (
        optimizer_variant_id == "hybrid_blockwise_adamw8bit"
        and descriptor.kind() == ParameterKind.matrix_weight
        and element_count >= _BLOCKWISE_Q8_ELEMENT_THRESHOLD
    ):
        return _BLOCKWISE_Q8_REPRESENTATION
    return _BINARY32_REPRESENTATION


def _require_finite_bits(
    values: List[UInt32], require_nonnegative: Bool
) raises CompletedResetValidationError:
    for bits in values:
        var value = bitcast[DType.float32](bits)
        if not isfinite(value) or (
            require_nonnegative and (bits & _FP32_SIGN_MASK) != 0
        ):
            raise _failure(CompletedResetValidationRule.snapshot_finite_domain)


def _require_product_domain(
    payload: CompletedResetBinary32Payload,
) raises CompletedResetValidationError:
    for bits in payload.bits():
        var value = bitcast[DType.float32](bits)
        if not isfinite(value) or (bits & _FP32_SIGN_MASK) != 0 or value > 1.0:
            raise _failure(CompletedResetValidationRule.snapshot_finite_domain)


def _require_moment(
    moment: CompletedResetMomentSnapshot,
    expected_representation: String,
    element_count: UInt64,
) raises CompletedResetValidationError:
    if moment.representation_id() != expected_representation:
        raise _failure(CompletedResetValidationRule.snapshot_representation)
    if expected_representation == _BINARY32_REPRESENTATION:
        if (
            not moment.has_binary32()
            or moment.has_codes()
            or moment.has_scales()
        ):
            raise _failure(CompletedResetValidationRule.snapshot_representation)
        _require_binary32_payload(
            moment.binary32_payload(),
            element_count,
            CompletedResetValidationRule.snapshot_payload,
        )
        return
    if (
        moment.has_binary32()
        or not moment.has_codes()
        or not moment.has_scales()
    ):
        raise _failure(CompletedResetValidationRule.snapshot_representation)
    var scale_count = element_count // _BLOCKWISE_Q8_BLOCK_SIZE + (
        UInt64(0) if element_count % _BLOCKWISE_Q8_BLOCK_SIZE
        == 0 else UInt64(1)
    )
    _require_byte_payload(
        moment.codes_payload(),
        element_count,
        CompletedResetValidationRule.snapshot_payload,
    )
    _require_binary32_payload(
        moment.scales_payload(),
        scale_count,
        CompletedResetValidationRule.snapshot_payload,
    )
    _require_finite_bits(moment.scales_payload().bits(), True)


def _require_ledger(
    model: ModelConfiguration, ledger: CompletedResetLedgerSnapshot
) raises CompletedResetValidationError:
    if (
        _hash_bytes(
            ledger.canonical_payload(),
            CompletedResetValidationRule.snapshot_payload,
        )
        != ledger.payload_sha256()
    ):
        raise _failure(CompletedResetValidationRule.snapshot_payload)
    if not _is_lowercase_sha256(ledger.initialization_identity_sha256()):
        raise _failure(CompletedResetValidationRule.ledger_domain)
    var prior_block = Int32(-1)
    var prior_intermediate = Int32(-1)
    for index in range(Int(ledger.entry_count())):
        var entry = ledger.entry_at(UInt64(index))
        var ordered = entry.block_number() > prior_block or (
            entry.block_number() == prior_block
            and entry.intermediate_index() > prior_intermediate
        )
        if (
            not ordered
            or entry.block_number() < 0
            or entry.block_number() >= model.block_count()
            or entry.intermediate_index() < 0
            or entry.intermediate_index() >= model.intermediate_width()
            or entry.reset_generation() < UInt32(1)
            or entry.reset_generation() > _MAXIMUM_RESET_GENERATION
        ):
            raise _failure(CompletedResetValidationRule.ledger_domain)
        prior_block = entry.block_number()
        prior_intermediate = entry.intermediate_index()


def _find_parameter(
    plan: ParameterShapePlan, role: GraphParameterRole, block_number: Int32
) raises CompletedResetValidationError -> Int64:
    for index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(index))
        except _:
            raise _failure(CompletedResetValidationRule.input_authentication)
        if (
            not descriptor.has_block_ordinal()
            or descriptor.graph_role() != role
        ):
            continue
        try:
            if descriptor.block_ordinal() == block_number:
                return Int64(index)
        except _:
            raise _failure(CompletedResetValidationRule.input_authentication)
    raise _failure(CompletedResetValidationRule.selected_parameter_material)
