"""MAX GPU reset execution helpers for ModelOptimizerOps."""

from std.collections import List
from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.max_gpu_digest_ops import (
    GpuDigestScratch,
    gpu_enqueue_fingerprint_message,
    gpu_sync_and_hash_fp_with_status,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_helpers import (
    GpuMastersAndStates,
    GpuOptimizerTemps,
    gpu_encode_q8_moments,
    gpu_upload_scalars,
    gpu_validate_cohort_products,
    gpu_validate_param_moments,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_reset_adapter import (
    enqueue_max_gpu_decode_reset_q8_moment,
    enqueue_max_gpu_reset_cohort_products,
    enqueue_max_gpu_reset_fp32_moment,
    enqueue_max_gpu_reset_parameter,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelParameterOptimizerBuffers,
    ModelResetStepOutput,
    STATUS_INVALID_FP32_STATE,
    raise_optimizer_reset_status_failure,
)
from kamerton_mojo.engine.device_backend import (
    ModelExecutionFailure,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import GpuBufferSlot
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    rebuild_model_parameters,
)
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
    _ResidentParameterReset,
)


def _enqueue_gpu_reset_q8_moments(
    context: DeviceContext,
    canonical_name: String,
    mut prior: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: DeviceBuffer[DType.uint8],
    mut unsigned_cb: DeviceBuffer[DType.uint8],
    mut selected: DeviceBuffer[DType.uint8],
    mut touched: DeviceBuffer[DType.uint8],
    mut status: DeviceBuffer[DType.int32],
    threads: Int,
    mut temps: GpuOptimizerTemps,
) raises -> ModelParameterOptimizerBuffers[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]:
    var element_count = len(selected)
    var first_log = context.enqueue_create_buffer[DType.float32](element_count)
    var second_log = context.enqueue_create_buffer[DType.float32](element_count)
    enqueue_max_gpu_decode_reset_q8_moment(
        context,
        prior.q8_first_codes[0].buf,
        prior.q8_first_scales[0].buf,
        signed_cb,
        selected,
        touched,
        first_log,
        threads,
    )
    enqueue_max_gpu_decode_reset_q8_moment(
        context,
        prior.q8_second_codes[0].buf,
        prior.q8_second_scales[0].buf,
        unsigned_cb,
        selected,
        touched,
        second_log,
        threads,
    )
    var encoded = gpu_encode_q8_moments(
        context,
        canonical_name,
        first_log,
        second_log,
        prior,
        signed_cb,
        unsigned_cb,
        touched,
        STATUS_INVALID_FP32_STATE,
        status,
    )
    temps.f32.append(first_log^)
    temps.f32.append(second_log^)
    return encoded^


def _enqueue_gpu_reset_fp32_moments(
    context: DeviceContext,
    canonical_name: String,
    mut prior_state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut selected: DeviceBuffer[DType.uint8],
    threads: Int,
) raises -> ModelParameterOptimizerBuffers[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]:
    var count = len(selected)
    var first = context.enqueue_create_buffer[DType.float32](count)
    var second = context.enqueue_create_buffer[DType.float32](count)
    enqueue_max_gpu_reset_fp32_moment(
        context, prior_state.fp32_first[0].buf, selected, first, threads
    )
    enqueue_max_gpu_reset_fp32_moment(
        context, prior_state.fp32_second[0].buf, selected, second, threads
    )
    return ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ](
        canonical_name,
        GpuBufferSlot[DType.float32](first^),
        GpuBufferSlot[DType.float32](second^),
    )


struct _GpuCohortPair(Movable):
    var first: Optional[DeviceBuffer[DType.float32]]
    var second: Optional[DeviceBuffer[DType.float32]]

    def __init__(
        out self,
        var first: DeviceBuffer[DType.float32],
        var second: DeviceBuffer[DType.float32],
    ):
        self.first = Optional(first^)
        self.second = Optional(second^)


def _enqueue_gpu_reset_param(
    context: DeviceContext,
    mut prior_param: DeviceBuffer[DType.float32],
    mut prior_state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut signed_cb: List[GpuBufferSlot[DType.uint8]],
    mut unsigned_cb: List[GpuBufferSlot[DType.uint8]],
    item: _ResidentParameterReset,
    mut status: DeviceBuffer[DType.int32],
    threads: Int,
    mut temps: GpuOptimizerTemps,
    mut next_slots: List[GpuBufferSlot[DType.float32]],
    mut next_states: List[
        ModelParameterOptimizerBuffers[
            GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
        ]
    ],
) raises:
    if (
        prior_state.canonical_name != item.canonical_name
        or len(prior_param) != item.element_count
        or prior_state.uses_blockwise_q8() != item.uses_q8
    ):
        raise Error("optimizer:state_inventory_mismatch")
    enqueue_max_gpu_finite_scan[DType.float32](
        context, prior_param, len(prior_param), status, STATUS_NON_FINITE
    )
    gpu_validate_param_moments(
        context,
        len(prior_param),
        prior_state,
        signed_cb,
        unsigned_cb,
        STATUS_INVALID_FP32_STATE,
        status,
    )
    var selected = gpu_upload_scalars[DType.uint8](context, item.selected)
    var repl = gpu_upload_scalars[DType.float32](context, item.replacements)
    var touched = gpu_upload_scalars[DType.uint8](context, item.touched_blocks)
    var next_param = context.enqueue_create_buffer[DType.float32](
        len(prior_param)
    )
    enqueue_max_gpu_reset_parameter(
        context, prior_param, repl, selected, next_param, threads
    )
    var next_state: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ]
    if item.uses_q8:
        next_state = _enqueue_gpu_reset_q8_moments(
            context,
            item.canonical_name,
            prior_state,
            signed_cb[0].buf,
            unsigned_cb[0].buf,
            selected,
            touched,
            status,
            threads,
            temps,
        )
    else:
        next_state = _enqueue_gpu_reset_fp32_moments(
            context, item.canonical_name, prior_state, selected, threads
        )
    temps.f32.append(repl^)
    temps.u8.append(selected^)
    temps.u8.append(touched^)
    next_slots.append(GpuBufferSlot[DType.float32](next_param^))
    next_states.append(next_state^)


def _enqueue_gpu_reset_cohorts(
    context: DeviceContext,
    threads: Int,
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    cohort_mask_host: List[UInt8],
    mut status: DeviceBuffer[DType.int32],
    mut temps: GpuOptimizerTemps,
) raises -> _GpuCohortPair:
    var cohorts = len(cohort_mask_host)
    gpu_validate_cohort_products(context, current, cohorts, status)
    var cohort_mask = gpu_upload_scalars[DType.uint8](context, cohort_mask_host)
    var next_first = context.enqueue_create_buffer[DType.float32](cohorts)
    var next_second = context.enqueue_create_buffer[DType.float32](cohorts)
    enqueue_max_gpu_reset_cohort_products(
        context,
        current.first_beta_products.buf,
        current.second_beta_products.buf,
        cohort_mask,
        next_first,
        next_second,
        threads,
    )
    temps.u8.append(cohort_mask^)
    return _GpuCohortPair(next_first^, next_second^)


def _enqueue_gpu_reset_all_params(
    context: DeviceContext,
    threads: Int,
    mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    request: _ResidentNumericalResetRequest,
    mut status: DeviceBuffer[DType.int32],
    mut temps: GpuOptimizerTemps,
) raises -> GpuMastersAndStates:
    var count = masters.slot_count()
    var next_slots = List[GpuBufferSlot[DType.float32]](capacity=count)
    var next_states = List[
        ModelParameterOptimizerBuffers[
            GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
        ]
    ](capacity=count)
    var selected_total = UInt64(0)
    for idx in range(count):
        _enqueue_gpu_reset_param(
            context,
            masters.slot_ptr(idx)[].buf,
            current.parameter_states[idx],
            current.signed_codebook,
            current.unsigned_codebook,
            request.parameters[idx],
            status,
            threads,
            temps,
            next_slots,
            next_states,
        )
        selected_total += request.parameters[idx].selected_element_count
    if selected_total != request.expected_selected_element_count:
        raise Error("optimizer:reset_selection_count_mismatch")
    var next_masters = rebuild_model_parameters(
        next_slots^, len(masters.blocks), len(masters.output_bias) == 1
    )
    return GpuMastersAndStates(next_masters^, next_states^)


def gpu_apply_reset(
    context: DeviceContext,
    threads: Int,
    mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
    mut current: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    mut fingerprint_template: GpuBufferSlot[DType.uint8],
    fingerprint_offsets: List[Int],
    request: _ResidentNumericalResetRequest,
    mut status: DeviceBuffer[DType.int32],
    mut scratch: GpuDigestScratch,
) raises ModelExecutionFailure -> ModelResetStepOutput[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]:
    var count = masters.slot_count()
    var temps = GpuOptimizerTemps()
    var next_cohorts: _GpuCohortPair
    var next_all: GpuMastersAndStates
    var status_code: Int32
    var next_fp: String
    try:
        if count != len(request.parameters) or count != len(
            current.parameter_states
        ):
            raise Error("optimizer:state_inventory_mismatch")
        next_cohorts = _enqueue_gpu_reset_cohorts(
            context, threads, current, request.cohort_mask, status, temps
        )
        next_all = _enqueue_gpu_reset_all_params(
            context, threads, masters, current, request, status, temps
        )
        var fp_bytes = gpu_enqueue_fingerprint_message(
            context,
            next_all.masters.value(),
            fingerprint_template.buf,
            fingerprint_offsets,
            threads,
            scratch,
        )
        status_code, next_fp = gpu_sync_and_hash_fp_with_status(
            context, fp_bytes, status, scratch, temps^
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))
    raise_optimizer_reset_status_failure(status_code)
    return ModelResetStepOutput[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ](
        next_all.masters.take(),
        next_all.states.take(),
        GpuBufferSlot[DType.float32](next_cohorts.first.take()),
        GpuBufferSlot[DType.float32](next_cohorts.second.take()),
        next_fp,
    )
