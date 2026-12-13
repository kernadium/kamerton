"""MAX GPU implementation of ModelOptimizerOps over existing device-program adapters."""

from std.collections import List
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.max_gpu_adamw32_adapter import (
    _build_adamw_parameter_launch_buffers,
    enqueue_max_gpu_adamw32_parameter,
    enqueue_max_gpu_advance_adamw32_products,
    enqueue_max_gpu_advance_adamw32_update_count,
)
from kamerton_mojo.engine._internal.max_gpu_digest_ops import (
    GpuDigestScratch,
    gpu_enqueue_fingerprint_message,
    gpu_enqueue_gradient_message,
    gpu_sync_and_hash_fp,
    gpu_sync_and_hash_grad,
    gpu_sync_status,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_helpers import (
    GpuMastersAndStates,
    GpuOptimizerTemps,
    gpu_download_scalars,
    gpu_finalize_update_param_state,
    gpu_update_scalars,
    gpu_upload_scalars,
    gpu_validate_cohort_products,
    gpu_validate_param_moments,
)
from kamerton_mojo.engine._internal.max_gpu_q8_optimizer_adapter import (
    enqueue_max_gpu_hybrid_q8_adamw_parameter,
)
from kamerton_mojo.engine._internal.max_gpu_reset_ops import gpu_apply_reset
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelOptimizerOps,
    ModelOptimizerStepOutput,
    ModelParameterOptimizerBuffers,
    ModelResetStepOutput,
    STATUS_INVALID_Q8_STATE,
    STATUS_UPDATE_COUNT_OVERFLOW,
    find_gradient_buffer_index,
    raise_optimizer_update_status_failure,
)
from kamerton_mojo.engine.device_backend import (
    ModelExecutionFailure,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    GpuBufferSlot,
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    rebuild_model_parameters,
)
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentNumericalUpdateRequest,
    _ResidentParameterUpdate,
)


comptime _GpuOptBuffers = ModelOptimizerBuffers[
    GpuBufferSlot[DType.float32],
    GpuBufferSlot[DType.uint8],
    GpuBufferSlot[DType.uint64],
]
comptime _GpuStepOut = ModelOptimizerStepOutput[
    GpuBufferSlot[DType.float32],
    GpuBufferSlot[DType.uint8],
    GpuBufferSlot[DType.uint64],
]
comptime _GpuResetOut = ModelResetStepOutput[
    GpuBufferSlot[DType.float32],
    GpuBufferSlot[DType.uint8],
]


struct _GpuCohortUpdate(Movable):
    var active: Optional[DeviceBuffer[DType.uint8]]
    var first: Optional[DeviceBuffer[DType.float32]]
    var second: Optional[DeviceBuffer[DType.float32]]
    var count: Optional[DeviceBuffer[DType.uint64]]

    def __init__(
        out self,
        var active: DeviceBuffer[DType.uint8],
        var first: DeviceBuffer[DType.float32],
        var second: DeviceBuffer[DType.float32],
        var count: DeviceBuffer[DType.uint64],
    ):
        self.active = Optional(active^)
        self.first = Optional(first^)
        self.second = Optional(second^)
        self.count = Optional(count^)


struct _GpuParamBuffers(Movable):
    var param: Optional[DeviceBuffer[DType.float32]]
    var first: Optional[DeviceBuffer[DType.float32]]
    var second: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        var param: DeviceBuffer[DType.float32],
        var first: DeviceBuffer[DType.float32],
        var second: DeviceBuffer[DType.float32],
    ):
        self.param = Optional(param^)
        self.first = Optional(first^)
        self.second = Optional(second^)


def _enqueue_gpu_update_cohorts(
    context: DeviceContext,
    threads: Int,
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    request: _ResidentNumericalUpdateRequest,
    mut status: DeviceBuffer[DType.int32],
) raises -> _GpuCohortUpdate:
    var cohorts = len(request.active_cohorts)
    gpu_validate_cohort_products(context, current, cohorts, status)
    var active = gpu_upload_scalars[DType.uint8](
        context, request.active_cohorts
    )
    var next_first = context.enqueue_create_buffer[DType.float32](cohorts)
    var next_second = context.enqueue_create_buffer[DType.float32](cohorts)
    var next_count = context.enqueue_create_buffer[DType.uint64](1)
    enqueue_max_gpu_advance_adamw32_products(
        context,
        current.first_beta_products.buf,
        current.second_beta_products.buf,
        next_first,
        next_second,
        active,
        request.beta_one,
        request.beta_two,
        threads,
    )
    enqueue_max_gpu_advance_adamw32_update_count(
        context,
        current.update_count.buf,
        next_count,
        status,
        STATUS_UPDATE_COUNT_OVERFLOW,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_first, cohorts, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_second, cohorts, status, STATUS_NON_FINITE
    )
    return _GpuCohortUpdate(active^, next_first^, next_second^, next_count^)


def _enqueue_gpu_update_param_step(
    context: DeviceContext,
    threads: Int,
    mut param: DeviceBuffer[DType.float32],
    mut grad: DeviceBuffer[DType.float32],
    mut state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: List[GpuBufferSlot[DType.uint8]],
    mut unsigned_cb: List[GpuBufferSlot[DType.uint8]],
    mut next_first: DeviceBuffer[DType.float32],
    mut next_second: DeviceBuffer[DType.float32],
    mut active: DeviceBuffer[DType.uint8],
    policy: _ResidentParameterUpdate,
    mut status: DeviceBuffer[DType.int32],
) raises -> _GpuParamBuffers:
    var count = len(param)
    if (
        state.canonical_name != policy.canonical_name
        or policy.element_count != count
        or len(grad) != count
        or policy.uses_blockwise_q8() != state.uses_blockwise_q8()
    ):
        raise Error("optimizer:state_inventory_mismatch")
    gpu_validate_param_moments(
        context,
        count,
        state,
        signed_cb,
        unsigned_cb,
        STATUS_INVALID_Q8_STATE,
        status,
    )
    var next_p = context.enqueue_create_buffer[DType.float32](count)
    var next_m1 = context.enqueue_create_buffer[DType.float32](count)
    var next_m2 = context.enqueue_create_buffer[DType.float32](count)
    var launch = _build_adamw_parameter_launch_buffers(
        param,
        grad,
        next_first,
        next_second,
        next_p,
        next_m1,
        next_m2,
        active,
        gpu_update_scalars(policy.scalars),
        status,
        STATUS_NON_FINITE,
        threads,
    )
    if policy.uses_blockwise_q8():
        enqueue_max_gpu_hybrid_q8_adamw_parameter(
            context,
            launch,
            state.q8_first_codes[0].buf,
            state.q8_first_scales[0].buf,
            state.q8_second_codes[0].buf,
            state.q8_second_scales[0].buf,
            signed_cb[0].buf,
            unsigned_cb[0].buf,
        )
    else:
        enqueue_max_gpu_adamw32_parameter(
            context, launch, state.fp32_first[0].buf, state.fp32_second[0].buf
        )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_p, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_m1, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_m2, count, status, STATUS_NON_FINITE
    )
    return _GpuParamBuffers(next_p^, next_m1^, next_m2^)


def _enqueue_gpu_update_all_params[
    dtype: DType
](
    context: DeviceContext,
    threads: Int,
    mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
    mut gradients: List[ModelGradientBuffer[MaxGpuComputeBackend[dtype]]],
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    mut next_first: DeviceBuffer[DType.float32],
    mut next_second: DeviceBuffer[DType.float32],
    mut active: DeviceBuffer[DType.uint8],
    request: _ResidentNumericalUpdateRequest,
    mut status: DeviceBuffer[DType.int32],
    mut temps: GpuOptimizerTemps,
) raises -> GpuMastersAndStates:
    var count = masters.slot_count()
    if count != len(request.parameters) or count != len(
        current.parameter_states
    ):
        raise Error("optimizer:state_inventory_mismatch")
    var next_slots = List[GpuBufferSlot[DType.float32]](capacity=count)
    var next_states = List[
        ModelParameterOptimizerBuffers[
            GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
        ]
    ](capacity=count)
    for idx in range(count):
        var grad_idx = find_gradient_buffer_index(
            gradients, request.parameters[idx].canonical_name
        )
        var step = _enqueue_gpu_update_param_step(
            context,
            threads,
            masters.slot_ptr(idx)[].buf,
            gradients[grad_idx].values.buf,
            current.parameter_states[idx],
            current.signed_codebook,
            current.unsigned_codebook,
            next_first,
            next_second,
            active,
            request.parameters[idx],
            status,
        )
        var next_state = gpu_finalize_update_param_state(
            context,
            step.first.take(),
            step.second.take(),
            current.parameter_states[idx],
            current.signed_codebook,
            current.unsigned_codebook,
            request.parameters[idx],
            status,
            temps,
        )
        next_slots.append(GpuBufferSlot[DType.float32](step.param.take()))
        next_states.append(next_state^)
    var next_masters = rebuild_model_parameters(
        next_slots^, len(masters.blocks), len(masters.output_bias) == 1
    )
    return GpuMastersAndStates(next_masters^, next_states^)


struct MaxGpuOptimizerOps[dtype: DType](ModelOptimizerOps):
    """MAX GPU ModelOptimizerOps over MaxGpuComputeBackend[dtype]."""

    comptime Backend = MaxGpuComputeBackend[Self.dtype]
    comptime U8 = GpuBufferSlot[DType.uint8]
    comptime U64 = GpuBufferSlot[DType.uint64]

    var _digest_scratch: GpuDigestScratch

    def __init__(out self):
        self._digest_scratch = GpuDigestScratch()

    def upload_u8(
        mut self, mut backend: Self.Backend, values: List[UInt8]
    ) raises -> Self.U8:
        return Self.U8(
            gpu_upload_scalars[DType.uint8](backend._state.context, values)
        )

    def upload_u64(
        mut self, mut backend: Self.Backend, values: List[UInt64]
    ) raises -> Self.U64:
        return Self.U64(
            gpu_upload_scalars[DType.uint64](backend._state.context, values)
        )

    def upload_f32_words(
        mut self, mut backend: Self.Backend, words: List[UInt32]
    ) raises -> Self.Backend.F32:
        var values = List[Float32](capacity=len(words))
        for word in words:
            values.append(bitcast[DType.float32](word))
        return Self.Backend.F32(
            gpu_upload_scalars[DType.float32](backend._state.context, values)
        )

    def download_u8(
        mut self, mut backend: Self.Backend, mut buf: Self.U8
    ) raises -> List[UInt8]:
        return gpu_download_scalars[DType.uint8](
            backend._state.context, buf.buf
        )

    def download_u64(
        mut self, mut backend: Self.Backend, mut buf: Self.U64
    ) raises -> List[UInt64]:
        return gpu_download_scalars[DType.uint64](
            backend._state.context, buf.buf
        )

    def download_f32_words(
        mut self, mut backend: Self.Backend, mut buf: Self.Backend.F32
    ) raises -> List[UInt32]:
        var values = gpu_download_scalars[DType.float32](
            backend._state.context, buf.buf
        )
        var words = List[UInt32](capacity=len(values))
        for val in values:
            words.append(bitcast[DType.uint32](val))
        return words^

    def compute_parameter_fingerprint(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut template: Self.U8,
        offsets: List[Int],
    ) raises -> String:
        var temps = GpuOptimizerTemps()
        var byte_count = gpu_enqueue_fingerprint_message(
            backend._state.context,
            masters,
            template.buf,
            offsets,
            backend._state.threads,
            self._digest_scratch,
        )
        return gpu_sync_and_hash_fp(
            backend._state.context, byte_count, self._digest_scratch, temps^
        )

    def compute_gradient_digest(
        mut self,
        mut backend: Self.Backend,
        mut gradients: List[ModelGradientBuffer[Self.Backend]],
        mut buffers: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
    ) raises -> String:
        var temps = GpuOptimizerTemps()
        var byte_count = gpu_enqueue_gradient_message[Self.dtype](
            backend._state.context,
            gradients,
            buffers,
            backend._state.threads,
            self._digest_scratch,
        )
        return gpu_sync_and_hash_grad(
            backend._state.context, byte_count, self._digest_scratch, temps^
        )

    def apply_update(
        mut self,
        mut backend: MaxGpuComputeBackend[Self.dtype],
        mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
        mut gradients: List[
            ModelGradientBuffer[MaxGpuComputeBackend[Self.dtype]]
        ],
        mut current: _GpuOptBuffers,
        request: _ResidentNumericalUpdateRequest,
        mut status: GpuBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _GpuStepOut:
        var temps = GpuOptimizerTemps()
        var cohorts: _GpuCohortUpdate
        var next_all: GpuMastersAndStates
        var status_code: Int32
        try:
            backend.reset_status(status)
            cohorts = _enqueue_gpu_update_cohorts(
                backend._state.context,
                backend._state.threads,
                current,
                request,
                status.buf,
            )
            next_all = _enqueue_gpu_update_all_params[Self.dtype](
                backend._state.context,
                backend._state.threads,
                masters,
                gradients,
                current,
                cohorts.first.value(),
                cohorts.second.value(),
                cohorts.active.value(),
                request,
                status.buf,
                temps,
            )
            temps.u8.append(cohorts.active.take())
            status_code = gpu_sync_status(
                backend._state.context,
                status.buf,
                self._digest_scratch,
                temps^,
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        raise_optimizer_update_status_failure(status_code)
        return ModelOptimizerStepOutput[Self.Backend.F32, Self.U8, Self.U64](
            next_all.masters.take(),
            next_all.states.take(),
            Self.Backend.F32(cohorts.first.take()),
            Self.Backend.F32(cohorts.second.take()),
            Self.U64(cohorts.count.take()),
        )

    def apply_reset(
        mut self,
        mut backend: MaxGpuComputeBackend[Self.dtype],
        mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
        mut current: _GpuOptBuffers,
        mut fingerprint_template: GpuBufferSlot[DType.uint8],
        fingerprint_offsets: List[Int],
        request: _ResidentNumericalResetRequest,
        mut status: GpuBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _GpuResetOut:
        try:
            backend.reset_status(status)
        except error:
            raise ModelExecutionFailure.execution(String(error))
        return gpu_apply_reset(
            backend._state.context,
            backend._state.threads,
            masters,
            current,
            fingerprint_template,
            fingerprint_offsets,
            request,
            status.buf,
            self._digest_scratch,
        )
