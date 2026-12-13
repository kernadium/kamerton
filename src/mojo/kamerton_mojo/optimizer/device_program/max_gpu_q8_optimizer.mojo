"""Optimizer-owned persisted blockwise-q8 AdamW device program."""

from max.gpu import barrier, block_dim, block_idx, thread_idx
from std.atomic import Atomic, Ordering
from std.memory import AddressSpace, bitcast, stack_allocation

from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
)
from kamerton_mojo.optimizer.device_program.max_gpu_adamw32 import (
    _AdamW32DeviceScalars,
    _adamw32_parameter_location,
    _adamw32_scalar_transition,
    _record_adamw32_non_finite,
)
from kamerton_mojo.optimizer.device_program.pointers import (
    DeviceFloat32Pointer,
    DeviceInt32Pointer,
    DeviceUInt8Pointer,
)
from kamerton_mojo.optimizer.q8.q8_element import (
    _Q8_BLOCK_SIZE,
    _Q8_INVALID_SCALE_BITS,
    _Q8PackedCodebook,
    _decode_q8_element,
    _encode_q8_value,
    _q8_is_endpoint_code,
    _q8_magnitude_bits,
    _q8_scale_word_is_valid,
    _q8_zero_code,
)


@always_inline
def _decode_q8_value(
    codes: DeviceUInt8Pointer,
    scales: DeviceFloat32Pointer,
    codebook: DeviceUInt8Pointer,
    logical_index: Int,
) -> Float32:
    return _decode_q8_element(
        codes.unsafe_offset(logical_index)[],
        scales.unsafe_offset(logical_index // _Q8_BLOCK_SIZE)[],
        _Q8PackedCodebook(codebook),
    )


@always_inline
def _q8_record_failure(status: DeviceInt32Pointer, failure_code: Int32):
    var expected = Int32(0)
    _ = Atomic[Int32].compare_exchange[
        DType.int32,
        success_ordering=Ordering.RELAXED,
        failure_ordering=Ordering.RELAXED,
    ](status, expected, failure_code)


@always_inline
def _q8_block_has_prior_failure(status: DeviceInt32Pointer) -> Bool:
    """Broadcast one status observation so the entire block skips together."""
    var shared_status = stack_allocation[
        1, Int32, address_space=AddressSpace.SHARED
    ]()
    if thread_idx.x == 0:
        shared_status[] = Atomic[Int32].load[ordering=Ordering.RELAXED](status)
    barrier()
    return shared_status[] != 0


def fill_uint8_device_kernel(
    destination: DeviceUInt8Pointer,
    value: UInt8,
    element_count: Int32,
):
    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index < Int(element_count):
        destination.unsafe_offset(logical_index)[] = value


@always_inline
def _validate_q8_block_endpoints(
    codes: DeviceUInt8Pointer,
    tid: Int,
    logical_index: Int,
    stop: Int,
    second_moment: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    var has_endpoint = UInt32(0)
    if logical_index < stop:
        var code = codes.unsafe_offset(logical_index)[]
        if _q8_is_endpoint_code(code, second_moment):
            has_endpoint = UInt32(1)

    var shared_endpoint = stack_allocation[
        _Q8_BLOCK_SIZE, UInt32, address_space=AddressSpace.SHARED
    ]()
    shared_endpoint.unsafe_offset(tid)[] = has_endpoint
    barrier()

    var stride = 128
    while stride > 0:
        if tid < stride:
            shared_endpoint.unsafe_offset(
                tid
            )[] |= shared_endpoint.unsafe_offset(tid + stride)[]
        barrier()
        stride //= 2

    if tid == 0 and shared_endpoint.unsafe_offset(0)[] == 0:
        _q8_record_failure(status, failure_code)


def validate_q8_moment_device_kernel(
    codes: DeviceUInt8Pointer,
    scales: DeviceFloat32Pointer,
    element_count: Int32,
    scale_count: Int32,
    second_moment: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    """Validate canonical zero/scale/endpoint form before a persisted read."""

    var block_number = Int(block_idx.x)
    if block_number >= Int(scale_count):
        return
    var tid = Int(thread_idx.x)
    var start = block_number * _Q8_BLOCK_SIZE
    var stop = min(start + _Q8_BLOCK_SIZE, Int(element_count))
    var logical_index = start + tid

    var scale = scales.unsafe_offset(block_number)[]
    var scale_bits = bitcast[DType.uint32](scale)
    if not _q8_scale_word_is_valid(scale_bits):
        if tid == 0:
            _q8_record_failure(status, failure_code)
        return

    if scale_bits == 0:
        var zero_code = _q8_zero_code(second_moment)
        if logical_index < stop:
            if codes.unsafe_offset(logical_index)[] != zero_code:
                _q8_record_failure(status, failure_code)
        return

    _validate_q8_block_endpoints(
        codes, tid, logical_index, stop, second_moment, status, failure_code
    )


def hybrid_q8_adamw_parameter_device_kernel(
    parameter: DeviceFloat32Pointer,
    gradient: DeviceFloat32Pointer,
    first_codes: DeviceUInt8Pointer,
    first_scales: DeviceFloat32Pointer,
    second_codes: DeviceUInt8Pointer,
    second_scales: DeviceFloat32Pointer,
    signed_codebook: DeviceUInt8Pointer,
    unsigned_codebook: DeviceUInt8Pointer,
    next_first_products: DeviceFloat32Pointer,
    next_second_products: DeviceFloat32Pointer,
    next_parameter: DeviceFloat32Pointer,
    next_first_moment: DeviceFloat32Pointer,
    next_second_moment: DeviceFloat32Pointer,
    active_cohorts: DeviceUInt8Pointer,
    element_count: Int32,
    scalars: _AdamW32DeviceScalars,
    status: DeviceInt32Pointer,
    nonfinite_failure_code: Int32,
):
    """Decode old storage and update from unquantized logical moments."""

    var location = _adamw32_parameter_location(element_count, status, scalars)
    var logical_index = location[0]
    if logical_index < 0:
        return
    var cohort_index = location[1]
    var first = _decode_q8_value(
        first_codes, first_scales, signed_codebook, logical_index
    )
    var second = _decode_q8_value(
        second_codes, second_scales, unsigned_codebook, logical_index
    )
    if active_cohorts.unsafe_offset(cohort_index)[] == 0:
        next_parameter.unsafe_offset(logical_index)[] = parameter.unsafe_offset(
            logical_index
        )[]
        next_first_moment.unsafe_offset(logical_index)[] = first
        next_second_moment.unsafe_offset(logical_index)[] = second
        return
    var candidate = _adamw32_scalar_transition(
        _AdamW32Element(
            parameter.unsafe_offset(logical_index)[],
            gradient.unsafe_offset(logical_index)[],
            first,
            second,
            next_first_products.unsafe_offset(cohort_index)[],
            next_second_products.unsafe_offset(cohort_index)[],
        ),
        scalars.hyperparameters(),
    )
    if not candidate.all_intermediates_finite:
        _record_adamw32_non_finite(status, nonfinite_failure_code)
        return
    next_parameter.unsafe_offset(logical_index)[] = candidate.parameter
    next_first_moment.unsafe_offset(logical_index)[] = candidate.first
    next_second_moment.unsafe_offset(logical_index)[] = candidate.second


@always_inline
def _reduce_q8_block_scale(
    logical_moment: DeviceFloat32Pointer,
    element_count: Int,
    block_number: Int,
    tid: Int,
    second_moment: Int32,
) -> UInt32:
    """GPU only: the block maximum of the 256 threads' magnitudes, by a shared-memory tree."""
    var logical_index = block_number * _Q8_BLOCK_SIZE + tid
    var magnitude_bits = UInt32(0)
    if logical_index < element_count:
        magnitude_bits = _q8_magnitude_bits(
            logical_moment.unsafe_offset(logical_index)[], second_moment
        )

    var shared_max = stack_allocation[
        _Q8_BLOCK_SIZE, UInt32, address_space=AddressSpace.SHARED
    ]()
    shared_max.unsafe_offset(tid)[] = magnitude_bits
    barrier()

    var stride = 128
    while stride > 0:
        if tid < stride:
            var other = shared_max.unsafe_offset(tid + stride)[]
            if other > shared_max.unsafe_offset(tid)[]:
                shared_max.unsafe_offset(tid)[] = other
        barrier()
        stride //= 2

    return shared_max.unsafe_offset(0)[]


@always_inline
def _encode_q8_block(
    logical_moment: DeviceFloat32Pointer,
    destination_codes: DeviceUInt8Pointer,
    destination_scales: DeviceFloat32Pointer,
    codebook: DeviceUInt8Pointer,
    element_count: Int,
    block_number: Int,
    second_moment: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    """GPU only: one thread per element; the scale comes from the block reduction."""
    var tid = Int(thread_idx.x)
    var logical_index = block_number * _Q8_BLOCK_SIZE + tid
    var scale_bits = _reduce_q8_block_scale(
        logical_moment,
        element_count,
        block_number,
        tid,
        second_moment,
    )
    if scale_bits == _Q8_INVALID_SCALE_BITS:
        if tid == 0:
            _q8_record_failure(status, failure_code)
        return
    if tid == 0:
        destination_scales.unsafe_offset(block_number)[] = bitcast[
            DType.float32
        ](scale_bits)
    if logical_index < element_count:
        destination_codes.unsafe_offset(logical_index)[] = _encode_q8_value(
            logical_moment.unsafe_offset(logical_index)[],
            scale_bits,
            second_moment,
            _Q8PackedCodebook(codebook),
        )


def encode_q8_moment_device_kernel(
    logical_moment: DeviceFloat32Pointer,
    destination_codes: DeviceUInt8Pointer,
    destination_scales: DeviceFloat32Pointer,
    codebook: DeviceUInt8Pointer,
    element_count: Int32,
    second_moment: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    """Canonically encode one independent tensor-local 256-value block."""

    var block_number = Int(block_idx.x)
    if block_number * _Q8_BLOCK_SIZE >= Int(element_count):
        return
    if _q8_block_has_prior_failure(status):
        return
    _encode_q8_block(
        logical_moment,
        destination_codes,
        destination_scales,
        codebook,
        Int(element_count),
        block_number,
        second_moment,
        status,
        failure_code,
    )
