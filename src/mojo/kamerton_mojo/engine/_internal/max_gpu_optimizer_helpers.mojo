"""Shared MAX GPU scalar transfer, digest, validation, and Q8 encoding helpers."""

from std.collections import List
from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.max_gpu_optimizer_reset_adapter import (
    enqueue_max_gpu_encode_reset_q8_moment,
    enqueue_max_gpu_validate_reset_fp32_state,
)
from kamerton_mojo.engine._internal.max_gpu_q8_optimizer_adapter import (
    enqueue_max_gpu_validate_q8_moment,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelParameterOptimizerBuffers,
    STATUS_INVALID_FP32_STATE,
    STATUS_INVALID_Q8_STATE,
    q8_scale_count,
)
from kamerton_mojo.optimizer.device_program.max_gpu_adamw32 import (
    _AdamW32DeviceScalars,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentParameterUpdate,
    _ResidentUpdateScalars,
)
from kamerton_mojo.engine.device_backend import STATUS_NON_FINITE
from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import gpu_upload_scalars
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import GpuBufferSlot
from kamerton_mojo.engine.model_parameters import ModelParameters


struct GpuOptimizerTemps(Movable):
    """Retains in-flight temporary device buffers until after stream sync."""

    var f32: List[DeviceBuffer[DType.float32]]
    var u8: List[DeviceBuffer[DType.uint8]]

    def __init__(out self):
        self.f32 = List[DeviceBuffer[DType.float32]]()
        self.u8 = List[DeviceBuffer[DType.uint8]]()


struct GpuMastersAndStates(Movable):
    var masters: Optional[ModelParameters[GpuBufferSlot[DType.float32]]]
    var states: Optional[
        List[
            ModelParameterOptimizerBuffers[
                GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
            ]
        ]
    ]

    def __init__(
        out self,
        var masters: ModelParameters[GpuBufferSlot[DType.float32]],
        var states: List[
            ModelParameterOptimizerBuffers[
                GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
            ]
        ],
    ):
        self.masters = Optional(masters^)
        self.states = Optional(states^)


def gpu_download_scalars[
    dtype: DType
](context: DeviceContext, mut source: DeviceBuffer[dtype]) raises -> List[
    Scalar[dtype]
]:
    var count = len(source)
    var host = context.enqueue_create_host_buffer[dtype](count)
    context.enqueue_copy(dst_buf=host, src_buf=source)
    context.synchronize()
    var out = List[Scalar[dtype]](capacity=count)
    for idx in range(count):
        out.append(host[idx])
    _ = host^
    return out^


def gpu_validate_cohort_products(
    context: DeviceContext,
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    expected_cohorts: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    if (
        len(current.first_beta_products.buf) != expected_cohorts
        or len(current.second_beta_products.buf) != expected_cohorts
        or len(current.update_count.buf) != 1
    ):
        raise Error("optimizer:state_inventory_mismatch")
    enqueue_max_gpu_validate_reset_fp32_state(
        context,
        current.first_beta_products.buf,
        False,
        True,
        status,
        STATUS_NON_FINITE,
        STATUS_INVALID_FP32_STATE,
    )
    enqueue_max_gpu_validate_reset_fp32_state(
        context,
        current.second_beta_products.buf,
        False,
        True,
        status,
        STATUS_NON_FINITE,
        STATUS_INVALID_FP32_STATE,
    )


def gpu_validate_param_moments(
    context: DeviceContext,
    element_count: Int,
    mut state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: List[GpuBufferSlot[DType.uint8]],
    mut unsigned_cb: List[GpuBufferSlot[DType.uint8]],
    q8_invalid_status: Int32,
    mut status: DeviceBuffer[DType.int32],
) raises:
    if state.uses_blockwise_q8():
        state.validate_q8_inventory(element_count, signed_cb, unsigned_cb)
        enqueue_max_gpu_validate_q8_moment(
            context,
            state.q8_first_codes[0].buf,
            state.q8_first_scales[0].buf,
            False,
            status,
            q8_invalid_status,
        )
        enqueue_max_gpu_validate_q8_moment(
            context,
            state.q8_second_codes[0].buf,
            state.q8_second_scales[0].buf,
            True,
            status,
            q8_invalid_status,
        )
        return
    state.validate_fp32_inventory(element_count)
    enqueue_max_gpu_validate_reset_fp32_state(
        context,
        state.fp32_first[0].buf,
        False,
        False,
        status,
        STATUS_NON_FINITE,
        STATUS_INVALID_FP32_STATE,
    )
    enqueue_max_gpu_validate_reset_fp32_state(
        context,
        state.fp32_second[0].buf,
        True,
        False,
        status,
        STATUS_NON_FINITE,
        STATUS_INVALID_FP32_STATE,
    )


def gpu_encode_q8_moments(
    context: DeviceContext,
    canonical_name: String,
    mut first_fp32: DeviceBuffer[DType.float32],
    mut second_fp32: DeviceBuffer[DType.float32],
    mut prior: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: DeviceBuffer[DType.uint8],
    mut unsigned_cb: DeviceBuffer[DType.uint8],
    mut touched: DeviceBuffer[DType.uint8],
    invalid_status: Int32,
    mut status: DeviceBuffer[DType.int32],
) raises -> ModelParameterOptimizerBuffers[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]:
    var count = len(first_fp32)
    var scales = q8_scale_count(count)
    var first_codes = context.enqueue_create_buffer[DType.uint8](count)
    var first_scales = context.enqueue_create_buffer[DType.float32](scales)
    var second_codes = context.enqueue_create_buffer[DType.uint8](count)
    var second_scales = context.enqueue_create_buffer[DType.float32](scales)
    enqueue_max_gpu_encode_reset_q8_moment(
        context,
        first_fp32,
        prior.q8_first_codes[0].buf,
        prior.q8_first_scales[0].buf,
        first_codes,
        first_scales,
        signed_cb,
        touched,
        False,
        status,
        invalid_status,
    )
    enqueue_max_gpu_encode_reset_q8_moment(
        context,
        second_fp32,
        prior.q8_second_codes[0].buf,
        prior.q8_second_scales[0].buf,
        second_codes,
        second_scales,
        unsigned_cb,
        touched,
        True,
        status,
        invalid_status,
    )
    return ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ](
        canonical_name,
        GpuBufferSlot[DType.uint8](first_codes^),
        GpuBufferSlot[DType.float32](first_scales^),
        GpuBufferSlot[DType.uint8](second_codes^),
        GpuBufferSlot[DType.float32](second_scales^),
    )


def gpu_update_scalars(
    scalars: _ResidentUpdateScalars,
) -> _AdamW32DeviceScalars:
    return _AdamW32DeviceScalars(
        cohort_base=Int32(scalars.cohort_base),
        cohort_stride=Int32(scalars.cohort_stride),
        cohort_mapping=Int32(scalars.cohort_mapping),
        beta_one=scalars.beta_one,
        beta_two=scalars.beta_two,
        learning_rate=scalars.learning_rate,
        optimizer_epsilon=scalars.epsilon,
        weight_decay=scalars.weight_decay,
        decay_enabled=Int32(1 if scalars.decay_enabled else 0),
    )


def gpu_finalize_update_param_state(
    context: DeviceContext,
    var next_m1: DeviceBuffer[DType.float32],
    var next_m2: DeviceBuffer[DType.float32],
    mut state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: List[GpuBufferSlot[DType.uint8]],
    mut unsigned_cb: List[GpuBufferSlot[DType.uint8]],
    policy: _ResidentParameterUpdate,
    mut status: DeviceBuffer[DType.int32],
    mut temps: GpuOptimizerTemps,
) raises -> ModelParameterOptimizerBuffers[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]:
    if not policy.uses_blockwise_q8():
        return ModelParameterOptimizerBuffers[
            GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
        ](
            policy.canonical_name,
            GpuBufferSlot[DType.float32](next_m1^),
            GpuBufferSlot[DType.float32](next_m2^),
        )
    var touched = gpu_upload_scalars[DType.uint8](
        context, policy.touched_blocks
    )
    var encoded = gpu_encode_q8_moments(
        context,
        policy.canonical_name,
        next_m1,
        next_m2,
        state,
        signed_cb[0].buf,
        unsigned_cb[0].buf,
        touched,
        STATUS_INVALID_Q8_STATE,
        status,
    )
    temps.f32.append(next_m1^)
    temps.f32.append(next_m2^)
    temps.u8.append(touched^)
    return encoded^
