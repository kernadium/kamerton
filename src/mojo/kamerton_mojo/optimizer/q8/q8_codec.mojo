"""OPT-STATE-001 CPU validator and decoder for persisted Q8 moment storage."""

from max.algorithm import parallelize
from std.collections import Array, List
from std.memory import Pointer, bitcast

from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.q8.q8_element import (
    _Q8_FP32_INFINITY_BITS,
    _Q8WordCodebook,
    _decode_q8_element,
    _nearest_q8_code,
    _q8_is_endpoint_code,
    _q8_scale_word_is_valid,
    _q8_zero_code,
)
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorage,
    OptimizerMomentStorageKind,
    OptimizerState,
)


def _q8_table(kind: OptimizerMomentKind) -> Array[UInt32, 256]:
    if kind == OptimizerMomentKind.first:
        return materialize[_SIGNED_Q8_CODEBOOK_BITS]()
    return materialize[_UNSIGNED_Q8_CODEBOOK_BITS]()


def _q8_second_moment(kind: OptimizerMomentKind) -> Int32:
    return Int32(1) if kind == OptimizerMomentKind.second else Int32(0)


comptime _Q8_PARALLEL_MIN_BLOCKS = 4


def _raise_first_block_error(
    block_errors: List[UInt8],
) raises OptimizerStateError:
    for block in range(len(block_errors)):
        var variant = block_errors[block]
        if variant != 0:
            raise OptimizerStateError(_variant=variant)


def _validate_frozen_q8_block_variant(
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scale: UInt32,
    start: Int,
    end: Int,
    second_moment: Int32,
    zero_code: UInt8,
) -> UInt8:
    if not _q8_scale_word_is_valid(scale):
        if (scale & _Q8_FP32_INFINITY_BITS) == _Q8_FP32_INFINITY_BITS:
            return OptimizerStateError.nonfinite_state_value._variant
        return OptimizerStateError.invalid_state_value._variant
    var endpoint = False
    for index in range(start, end):
        var code = codes_ptr.unsafe_offset(index)[]
        if scale == 0 and code != zero_code:
            return OptimizerStateError.invalid_state_value._variant
        if _q8_is_endpoint_code(code, second_moment):
            endpoint = True
    if scale != 0 and not endpoint:
        return OptimizerStateError.invalid_state_value._variant
    return UInt8(0)


def _validate_q8(
    codes: List[UInt8],
    scales: List[UInt32],
    element_count: UInt64,
    kind: OptimizerMomentKind,
) raises OptimizerStateError:
    if UInt64(len(codes)) != element_count or UInt64(
        len(scales)
    ) != element_count // 256 + UInt64(element_count % 256 != 0):
        raise OptimizerStateError.state_inventory_mismatch
    var count = len(scales)
    if count == 0:
        return
    var second_moment = _q8_second_moment(kind)
    var zero_code = _q8_zero_code(second_moment)
    var total = len(codes)
    var codes_ptr = codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var scales_ptr = scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var block_errors = List[UInt8](length=count, fill=0)
    var errors_ptr = block_errors.unsafe_ptr()

    def validate_block(
        block: Int,
    ) {
        imm codes_ptr,
        imm scales_ptr,
        imm errors_ptr,
        imm total,
        imm second_moment,
        imm zero_code,
    }:
        var start = block * 256
        var end = min(start + 256, total)
        errors_ptr.unsafe_offset(block)[] = _validate_frozen_q8_block_variant(
            codes_ptr,
            scales_ptr.unsafe_offset(block)[],
            start,
            end,
            second_moment,
            zero_code,
        )

    if count < _Q8_PARALLEL_MIN_BLOCKS:
        for block in range(count):
            validate_block(block)
    else:
        parallelize(validate_block, count)
    _raise_first_block_error(block_errors)


def _decode_q8_unchecked(
    codes: List[UInt8],
    scales: List[UInt32],
    kind: OptimizerMomentKind,
) raises OptimizerStateError -> List[UInt32]:
    var total = len(codes)
    var count = len(scales)
    var output = List[UInt32](length=total, fill=0)
    if count == 0:
        return output^
    var table = _q8_table(kind)
    var codes_ptr = codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var scales_ptr = scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var output_ptr = output.unsafe_ptr()
    var block_errors = List[UInt8](length=count, fill=0)
    var errors_ptr = block_errors.unsafe_ptr()

    def decode_block(
        block: Int,
    ) {
        imm codes_ptr,
        imm scales_ptr,
        imm output_ptr,
        imm errors_ptr,
        imm total,
        imm table,
    }:
        var codebook = _Q8WordCodebook(table.copy())
        var start = block * 256
        var end = min(start + 256, total)
        var scale = bitcast[DType.float32](scales_ptr.unsafe_offset(block)[])
        for index in range(start, end):
            var value = _decode_q8_element(
                codes_ptr.unsafe_offset(index)[],
                scale,
                codebook,
            )
            var bits = bitcast[DType.uint32](value)
            if (bits & _Q8_FP32_INFINITY_BITS) == _Q8_FP32_INFINITY_BITS:
                errors_ptr.unsafe_offset(
                    block
                )[] = OptimizerStateError.nonfinite_state_value._variant
                return
            output_ptr.unsafe_offset(index)[] = bits

    if count < _Q8_PARALLEL_MIN_BLOCKS:
        for block in range(count):
            decode_block(block)
    else:
        parallelize(decode_block, count)
    _raise_first_block_error(block_errors)
    return output^


def _decode_q8(
    codes: List[UInt8],
    scales: List[UInt32],
    kind: OptimizerMomentKind,
) raises OptimizerStateError -> List[UInt32]:
    _validate_q8(codes, scales, UInt64(len(codes)), kind)
    return _decode_q8_unchecked(codes, scales, kind)


def _nearest_q8(value: Float32, table: Array[UInt32, 256]) -> UInt8:
    """Shared nearest-code search over a table given as words."""
    return _nearest_q8_code(value, _Q8WordCodebook(table.copy()))


def _decode_moment_storage(
    storage: OptimizerMomentStorage,
    kind: OptimizerMomentKind,
    already_validated: Bool,
) raises OptimizerStateError -> List[UInt32]:
    if storage.storage_kind() == OptimizerMomentStorageKind.fp32:
        return storage._fp32_bits.copy()
    if already_validated:
        return _decode_q8_unchecked(
            storage._q8_codes, storage._q8_scale_bits, kind
        )
    return _decode_q8(storage._q8_codes, storage._q8_scale_bits, kind)


def _logical_moment_bits(
    state: OptimizerState,
    index: UInt64,
    kind: OptimizerMomentKind,
    already_validated: Bool = False,
) raises OptimizerStateError -> List[UInt32]:
    if index >= UInt64(len(state._parameter_states)):
        raise OptimizerStateError.index_out_of_range
    ref parameter_state = state._parameter_states[Int(index)]
    if kind == OptimizerMomentKind.first:
        return _decode_moment_storage(
            parameter_state._first_moment, kind, already_validated
        )
    return _decode_moment_storage(
        parameter_state._second_moment, kind, already_validated
    )
