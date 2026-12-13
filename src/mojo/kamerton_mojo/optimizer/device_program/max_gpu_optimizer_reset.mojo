"""Optimizer-owned fresh-output reset-material device program."""

from max.gpu import barrier, block_dim, block_idx, thread_idx
from std.math import isfinite
from std.memory import AddressSpace, bitcast, stack_allocation

from kamerton_mojo.optimizer.device_program.max_gpu_q8_optimizer import (
    _Q8_BLOCK_SIZE,
    _decode_q8_value,
    _encode_q8_block,
    _q8_block_has_prior_failure,
    _q8_record_failure,
)
from kamerton_mojo.optimizer.q8.q8_element import (
    _Q8_FP32_MAGNITUDE_MASK,
    _Q8_FP32_SIGN_BIT,
)
from kamerton_mojo.optimizer.device_program.pointers import (
    DeviceFloat32Pointer,
    DeviceInt32Pointer,
    DeviceUInt8Pointer,
)

comptime _NO_FP32_VALIDATION_FAILURE = UInt64(0xFFFFFFFFFFFFFFFF)
# hardware: not_hardware derived: implementation-owned power-of-two launch and
# reduction width for FP32 state validation, independent of q8 block storage.
comptime _FP32_STATE_VALIDATION_BLOCK_SIZE = 256


@always_inline
def _fp32_state_element_failure(
    value: Float32,
    second_moment: Int32,
    cohort_product: Int32,
    nonfinite_failure_code: Int32,
    invalid_failure_code: Int32,
) -> Int32:
    if not isfinite(value):
        return nonfinite_failure_code
    var bits = bitcast[DType.uint32](value)
    var magnitude = bits & _Q8_FP32_MAGNITUDE_MASK
    if second_moment != 0 and (
        (bits & _Q8_FP32_SIGN_BIT) != 0 and magnitude != 0
    ):
        return invalid_failure_code
    if cohort_product != 0 and (
        (bits & _Q8_FP32_SIGN_BIT) != 0 or value > Float32(1)
    ):
        return invalid_failure_code
    return Int32(0)


def validate_reset_fp32_state_device_kernel(
    values: DeviceFloat32Pointer,
    element_count: Int32,
    second_moment: Int32,
    cohort_product: Int32,
    status: DeviceInt32Pointer,
    nonfinite_failure_code: Int32,
    invalid_failure_code: Int32,
):
    """Authenticate one fp32 state image before any candidate computation."""

    if block_idx.x != 0:
        return
    if _q8_block_has_prior_failure(status):
        return

    var tid = Int(thread_idx.x)
    var count = Int(element_count)
    var first_failure = _NO_FP32_VALIDATION_FAILURE
    var logical_index = tid
    while logical_index < count:
        var failure_code = _fp32_state_element_failure(
            values.unsafe_offset(logical_index)[],
            second_moment,
            cohort_product,
            nonfinite_failure_code,
            invalid_failure_code,
        )
        if failure_code != 0:
            first_failure = (UInt64(logical_index) << UInt64(32)) | UInt64(
                UInt32(failure_code)
            )
            break
        logical_index += _FP32_STATE_VALIDATION_BLOCK_SIZE

    var shared_first = stack_allocation[
        _FP32_STATE_VALIDATION_BLOCK_SIZE,
        UInt64,
        address_space=AddressSpace.SHARED,
    ]()
    shared_first.unsafe_offset(tid)[] = first_failure
    barrier()

    var stride = _FP32_STATE_VALIDATION_BLOCK_SIZE // 2
    while stride > 0:
        if tid < stride:
            shared_first.unsafe_offset(tid)[] = min(
                shared_first.unsafe_offset(tid)[],
                shared_first.unsafe_offset(tid + stride)[],
            )
        barrier()
        stride //= 2

    if tid == 0:
        var winner = shared_first.unsafe_offset(0)[]
        if winner != _NO_FP32_VALIDATION_FAILURE:
            _q8_record_failure(
                status, Int32(UInt32(winner & UInt64(0xFFFFFFFF)))
            )


def reset_parameter_device_kernel(
    prior: DeviceFloat32Pointer,
    replacements: DeviceFloat32Pointer,
    selected: DeviceUInt8Pointer,
    candidate: DeviceFloat32Pointer,
    element_count: Int32,
):
    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index < Int(element_count):
        candidate.unsafe_offset(logical_index)[] = (
            replacements.unsafe_offset(
                logical_index
            )[] if selected.unsafe_offset(logical_index)[]
            != 0 else prior.unsafe_offset(logical_index)[]
        )


def reset_fp32_moment_device_kernel(
    prior: DeviceFloat32Pointer,
    selected: DeviceUInt8Pointer,
    candidate: DeviceFloat32Pointer,
    element_count: Int32,
):
    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index < Int(element_count):
        candidate.unsafe_offset(logical_index)[] = (
            Float32(0) if selected.unsafe_offset(logical_index)[]
            != 0 else prior.unsafe_offset(logical_index)[]
        )


def reset_cohort_products_device_kernel(
    prior_first: DeviceFloat32Pointer,
    prior_second: DeviceFloat32Pointer,
    selected: DeviceUInt8Pointer,
    candidate_first: DeviceFloat32Pointer,
    candidate_second: DeviceFloat32Pointer,
    cohort_count: Int32,
):
    var cohort_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if cohort_index < Int(cohort_count):
        var reset = selected.unsafe_offset(cohort_index)[] != 0
        candidate_first.unsafe_offset(cohort_index)[] = Float32(
            1
        ) if reset else prior_first.unsafe_offset(cohort_index)[]
        candidate_second.unsafe_offset(cohort_index)[] = Float32(
            1
        ) if reset else prior_second.unsafe_offset(cohort_index)[]


def decode_reset_q8_moment_device_kernel(
    prior_codes: DeviceUInt8Pointer,
    prior_scales: DeviceFloat32Pointer,
    codebook: DeviceUInt8Pointer,
    selected: DeviceUInt8Pointer,
    touched_blocks: DeviceUInt8Pointer,
    logical_candidate: DeviceFloat32Pointer,
    element_count: Int32,
):
    """Decode each touched block once and apply all of its logical resets."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    var block_number = logical_index // _Q8_BLOCK_SIZE
    if touched_blocks.unsafe_offset(block_number)[] == 0:
        return
    var decoded = _decode_q8_value(
        prior_codes, prior_scales, codebook, logical_index
    )
    logical_candidate.unsafe_offset(logical_index)[] = (
        Float32(0) if selected.unsafe_offset(logical_index)[] != 0 else decoded
    )


def encode_reset_q8_moment_device_kernel(
    logical_candidate: DeviceFloat32Pointer,
    prior_codes: DeviceUInt8Pointer,
    prior_scales: DeviceFloat32Pointer,
    candidate_codes: DeviceUInt8Pointer,
    candidate_scales: DeviceFloat32Pointer,
    codebook: DeviceUInt8Pointer,
    touched_blocks: DeviceUInt8Pointer,
    element_count: Int32,
    second_moment: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    """Encode each touched block once and byte-copy every untouched block."""

    var block_number = Int(block_idx.x)
    var start = block_number * _Q8_BLOCK_SIZE
    if start >= Int(element_count):
        return
    if _q8_block_has_prior_failure(status):
        return
    var tid = Int(thread_idx.x)
    var logical_index = start + tid
    if touched_blocks.unsafe_offset(block_number)[] == 0:
        if tid == 0:
            candidate_scales.unsafe_offset(
                block_number
            )[] = prior_scales.unsafe_offset(block_number)[]
        if logical_index < Int(element_count):
            candidate_codes.unsafe_offset(
                logical_index
            )[] = prior_codes.unsafe_offset(logical_index)[]
        return
    _encode_q8_block(
        logical_candidate,
        candidate_codes,
        candidate_scales,
        codebook,
        Int(element_count),
        block_number,
        second_moment,
        status,
        failure_code,
    )
