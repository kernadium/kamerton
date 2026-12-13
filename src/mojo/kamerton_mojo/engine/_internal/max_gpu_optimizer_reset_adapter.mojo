"""MAX runtime adapter for optimizer-owned reset device programs."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
)
from kamerton_mojo.optimizer.device_program.max_gpu_q8_optimizer import (
    _Q8_BLOCK_SIZE,
)
from kamerton_mojo.optimizer.device_program.max_gpu_optimizer_reset import (
    _FP32_STATE_VALIDATION_BLOCK_SIZE,
    decode_reset_q8_moment_device_kernel,
    encode_reset_q8_moment_device_kernel,
    reset_cohort_products_device_kernel,
    reset_fp32_moment_device_kernel,
    reset_parameter_device_kernel,
    validate_reset_fp32_state_device_kernel,
)


def enqueue_max_gpu_validate_reset_fp32_state(
    context: DeviceContext,
    mut values: DeviceBuffer[DType.float32],
    second_moment: Bool,
    cohort_product: Bool,
    mut status: DeviceBuffer[DType.int32],
    nonfinite_failure_code: Int32,
    invalid_failure_code: Int32,
) raises:
    context.enqueue_function[validate_reset_fp32_state_device_kernel](
        values.unsafe_ptr(),
        Int32(len(values)),
        Int32(1 if second_moment else 0),
        Int32(1 if cohort_product else 0),
        status.unsafe_ptr(),
        nonfinite_failure_code,
        invalid_failure_code,
        # hardware: not_hardware derived: one block reduces the lowest-index
        # failure across all strided lanes without an extra finalize launch.
        grid_dim=1,
        # hardware: not_hardware derived: implementation-owned FP32 reduction width.
        block_dim=_FP32_STATE_VALIDATION_BLOCK_SIZE,
    )


def enqueue_max_gpu_reset_parameter(
    context: DeviceContext,
    mut prior: DeviceBuffer[DType.float32],
    mut replacements: DeviceBuffer[DType.float32],
    mut selected: DeviceBuffer[DType.uint8],
    mut candidate: DeviceBuffer[DType.float32],
    threads_per_block: Int,
) raises:
    context.enqueue_function[reset_parameter_device_kernel](
        prior.unsafe_ptr(),
        replacements.unsafe_ptr(),
        selected.unsafe_ptr(),
        candidate.unsafe_ptr(),
        Int32(len(prior)),
        grid_dim=_block_count(len(prior), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_reset_fp32_moment(
    context: DeviceContext,
    mut prior: DeviceBuffer[DType.float32],
    mut selected: DeviceBuffer[DType.uint8],
    mut candidate: DeviceBuffer[DType.float32],
    threads_per_block: Int,
) raises:
    context.enqueue_function[reset_fp32_moment_device_kernel](
        prior.unsafe_ptr(),
        selected.unsafe_ptr(),
        candidate.unsafe_ptr(),
        Int32(len(prior)),
        grid_dim=_block_count(len(prior), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_reset_cohort_products(
    context: DeviceContext,
    mut prior_first: DeviceBuffer[DType.float32],
    mut prior_second: DeviceBuffer[DType.float32],
    mut selected: DeviceBuffer[DType.uint8],
    mut candidate_first: DeviceBuffer[DType.float32],
    mut candidate_second: DeviceBuffer[DType.float32],
    threads_per_block: Int,
) raises:
    context.enqueue_function[reset_cohort_products_device_kernel](
        prior_first.unsafe_ptr(),
        prior_second.unsafe_ptr(),
        selected.unsafe_ptr(),
        candidate_first.unsafe_ptr(),
        candidate_second.unsafe_ptr(),
        Int32(len(prior_first)),
        grid_dim=_block_count(len(prior_first), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_decode_reset_q8_moment(
    context: DeviceContext,
    mut prior_codes: DeviceBuffer[DType.uint8],
    mut prior_scales: DeviceBuffer[DType.float32],
    mut codebook: DeviceBuffer[DType.uint8],
    mut selected: DeviceBuffer[DType.uint8],
    mut touched_blocks: DeviceBuffer[DType.uint8],
    mut logical_candidate: DeviceBuffer[DType.float32],
    threads_per_block: Int,
) raises:
    context.enqueue_function[decode_reset_q8_moment_device_kernel](
        prior_codes.unsafe_ptr(),
        prior_scales.unsafe_ptr(),
        codebook.unsafe_ptr(),
        selected.unsafe_ptr(),
        touched_blocks.unsafe_ptr(),
        logical_candidate.unsafe_ptr(),
        Int32(len(prior_codes)),
        grid_dim=_block_count(len(prior_codes), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_encode_reset_q8_moment(
    context: DeviceContext,
    mut logical_candidate: DeviceBuffer[DType.float32],
    mut prior_codes: DeviceBuffer[DType.uint8],
    mut prior_scales: DeviceBuffer[DType.float32],
    mut candidate_codes: DeviceBuffer[DType.uint8],
    mut candidate_scales: DeviceBuffer[DType.float32],
    mut codebook: DeviceBuffer[DType.uint8],
    mut touched_blocks: DeviceBuffer[DType.uint8],
    second_moment: Bool,
    mut status: DeviceBuffer[DType.int32],
    failure_code: Int32,
) raises:
    context.enqueue_function[encode_reset_q8_moment_device_kernel](
        logical_candidate.unsafe_ptr(),
        prior_codes.unsafe_ptr(),
        prior_scales.unsafe_ptr(),
        candidate_codes.unsafe_ptr(),
        candidate_scales.unsafe_ptr(),
        codebook.unsafe_ptr(),
        touched_blocks.unsafe_ptr(),
        Int32(len(prior_codes)),
        Int32(1 if second_moment else 0),
        status.unsafe_ptr(),
        failure_code,
        grid_dim=max(
            1, (len(prior_codes) + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
        ),
        block_dim=_Q8_BLOCK_SIZE,
    )
