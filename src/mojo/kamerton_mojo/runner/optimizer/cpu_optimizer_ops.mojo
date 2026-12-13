"""Host CPU implementation of ModelOptimizerOps over CpuComputeBackend."""

from std.collections import List
from std.math import isfinite
from std.memory import bitcast

from kamerton_mojo.data_type.ordered_fp32 import _multiply32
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
from kamerton_mojo.engine.cpu_compute_backend import (
    CpuComputeBackend,
    HostBufferSlot,
)
from kamerton_mojo.engine.device_backend import (
    ModelExecutionFailure,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    rebuild_model_parameters,
)
from kamerton_mojo.kernels.core.cpu_dispatch import (
    cpu_physical_workers,
    dispatch_cpu_ranges,
)
from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
)
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentNumericalUpdateRequest,
    _ResidentParameterUpdate,
    _ResidentUpdateScalars,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    CpuMomentPair,
    CpuUpdatedParam,
    cpu_cohort_index,
    cpu_decode_q8_moment_pair,
    cpu_encode_q8_moment,
    cpu_first_nonzero_status,
    cpu_update_one_element,
)
from kamerton_mojo.runner.optimizer.cpu_reset_ops import (
    CpuParamStateStatus,
    cpu_apply_reset,
    cpu_compute_fingerprint_hex,
    cpu_compute_gradient_digest_hex,
    cpu_validate_cohort_inventory,
    cpu_validate_param_moments,
)


comptime _CpuOptBuffers = ModelOptimizerBuffers[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]
comptime _CpuStepOut = ModelOptimizerStepOutput[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]
comptime _CpuResetOut = ModelResetStepOutput[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
]


struct _CpuCohortUpdate(Movable):
    var status: Int32
    var first: Optional[HostBufferSlot[DType.float32]]
    var second: Optional[HostBufferSlot[DType.float32]]
    var count: Optional[HostBufferSlot[DType.uint64]]

    def __init__(
        out self,
        status: Int32,
        var first: HostBufferSlot[DType.float32],
        var second: HostBufferSlot[DType.float32],
        var count: HostBufferSlot[DType.uint64],
    ):
        self.status = status
        self.first = Optional(first^)
        self.second = Optional(second^)
        self.count = Optional(count^)


def _cpu_advance_cohorts(
    current: ModelOptimizerBuffers[
        HostBufferSlot[DType.float32],
        HostBufferSlot[DType.uint8],
        HostBufferSlot[DType.uint64],
    ],
    request: _ResidentNumericalUpdateRequest,
) raises -> _CpuCohortUpdate:
    var cohorts = len(request.active_cohorts)
    var status = cpu_validate_cohort_inventory(current, cohorts)
    var next_first = List[Float32](capacity=cohorts)
    var next_second = List[Float32](capacity=cohorts)
    for idx in range(cohorts):
        var first_val = current.first_beta_products.data[idx]
        var second_val = current.second_beta_products.data[idx]
        if request.active_cohorts[idx] != 0:
            first_val = _multiply32(first_val, request.beta_one)
            second_val = _multiply32(second_val, request.beta_two)
        if status == 0 and (
            not isfinite(first_val) or not isfinite(second_val)
        ):
            status = STATUS_NON_FINITE
        next_first.append(first_val)
        next_second.append(second_val)
    var count_val = current.update_count.data[0]
    var next_count = List[UInt64](capacity=1)
    if count_val == UInt64.MAX:
        if status == 0:
            status = STATUS_UPDATE_COUNT_OVERFLOW
        next_count.append(count_val)
    else:
        next_count.append(count_val + UInt64(1))
    return _CpuCohortUpdate(
        status,
        HostBufferSlot[DType.float32](next_first^),
        HostBufferSlot[DType.float32](next_second^),
        HostBufferSlot[DType.uint64](next_count^),
    )


def _cpu_hyperparameters(
    scalars: _ResidentUpdateScalars,
) -> _AdamW32Hyperparameters:
    return _AdamW32Hyperparameters(
        scalars.beta_one,
        scalars.beta_two,
        scalars.learning_rate,
        scalars.epsilon,
        scalars.weight_decay,
        scalars.decay_enabled,
    )


def _cpu_update_fp32_param_loop(
    param: List[Float32],
    grad: List[Float32],
    first: List[Float32],
    second: List[Float32],
    first_prod: List[Float32],
    second_prod: List[Float32],
    active: List[UInt8],
    scalars: _ResidentUpdateScalars,
) -> CpuUpdatedParam:
    var count = len(param)
    var next_p = List[Float32](length=count, fill=Float32(0))
    var next_m1 = List[Float32](length=count, fill=Float32(0))
    var next_m2 = List[Float32](length=count, fill=Float32(0))
    if count == 0:
        return CpuUpdatedParam(Int32(0), next_p^, next_m1^, next_m2^)
    var hyper = _cpu_hyperparameters(scalars)
    var task_status = List[Int32](
        length=cpu_physical_workers(count), fill=Int32(0)
    )
    var p_ptr = param.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var g_ptr = grad.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var f_ptr = first.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var s_ptr = second.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var fp_ptr = first_prod.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var sp_ptr = second_prod.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var act_ptr = active.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var np_ptr = next_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var n1_ptr = next_m1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var n2_ptr = next_m2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var st_ptr = task_status.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {
        imm p_ptr,
        imm g_ptr,
        imm f_ptr,
        imm s_ptr,
        imm fp_ptr,
        imm sp_ptr,
        imm act_ptr,
        imm np_ptr,
        imm n1_ptr,
        imm n2_ptr,
        imm st_ptr,
        imm scalars,
        imm hyper,
    }:
        for idx in range(start, stop):
            var c_idx = cpu_cohort_index(idx, scalars)
            var elem = _AdamW32Element(
                p_ptr.unsafe_offset(idx)[],
                g_ptr.unsafe_offset(idx)[],
                f_ptr.unsafe_offset(idx)[],
                s_ptr.unsafe_offset(idx)[],
                fp_ptr.unsafe_offset(c_idx)[],
                sp_ptr.unsafe_offset(c_idx)[],
            )
            var st = cpu_update_one_element(
                idx,
                hyper,
                elem,
                act_ptr.unsafe_offset(c_idx)[],
                np_ptr,
                n1_ptr,
                n2_ptr,
            )
            if st != 0 and st_ptr.unsafe_offset(task)[] == 0:
                st_ptr.unsafe_offset(task)[] = st

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(param) + len(grad) + len(first) + len(second)
    _ = len(first_prod) + len(second_prod) + len(active)
    return CpuUpdatedParam(
        cpu_first_nonzero_status(task_status), next_p^, next_m1^, next_m2^
    )


def _cpu_finalize_update_param_state(
    var next_m1: List[Float32],
    var next_m2: List[Float32],
    state: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_cb: List[HostBufferSlot[DType.uint8]],
    unsigned_cb: List[HostBufferSlot[DType.uint8]],
    policy: _ResidentParameterUpdate,
) -> CpuParamStateStatus:
    if not policy.uses_blockwise_q8():
        var fp32_state = ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ](
            policy.canonical_name,
            HostBufferSlot[DType.float32](next_m1^),
            HostBufferSlot[DType.float32](next_m2^),
        )
        return CpuParamStateStatus(Int32(0), Optional(fp32_state^))
    var enc1 = cpu_encode_q8_moment(
        next_m1,
        state.q8_first_codes[0].data,
        state.q8_first_scales[0].data,
        signed_cb[0].data,
        policy.touched_blocks,
        Int32(0),
        STATUS_INVALID_Q8_STATE,
    )
    var enc2 = cpu_encode_q8_moment(
        next_m2,
        state.q8_second_codes[0].data,
        state.q8_second_scales[0].data,
        unsigned_cb[0].data,
        policy.touched_blocks,
        Int32(1),
        STATUS_INVALID_Q8_STATE,
    )
    var code = enc1.status if enc1.status != 0 else enc2.status
    var q8_state = ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ](
        policy.canonical_name,
        enc1.codes.take(),
        enc1.scales.take(),
        enc2.codes.take(),
        enc2.scales.take(),
    )
    return CpuParamStateStatus(code, Optional(q8_state^))


def _cpu_update_one_param(
    param: List[Float32],
    grad: List[Float32],
    state: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_cb: List[HostBufferSlot[DType.uint8]],
    unsigned_cb: List[HostBufferSlot[DType.uint8]],
    next_first_prod: List[Float32],
    next_second_prod: List[Float32],
    active: List[UInt8],
    policy: _ResidentParameterUpdate,
    mut next_slots: List[HostBufferSlot[DType.float32]],
    mut next_states: List[
        ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ]
    ],
) raises -> Int32:
    var count = len(param)
    if (
        state.canonical_name != policy.canonical_name
        or policy.element_count != count
        or len(grad) != count
        or policy.uses_blockwise_q8() != state.uses_blockwise_q8()
    ):
        raise Error("optimizer:state_inventory_mismatch")
    var status = cpu_validate_param_moments(
        count, state, signed_cb, unsigned_cb, STATUS_INVALID_Q8_STATE
    )
    var moments: CpuMomentPair
    if policy.uses_blockwise_q8():
        moments = cpu_decode_q8_moment_pair(
            count,
            state.q8_first_codes[0].data,
            state.q8_first_scales[0].data,
            state.q8_second_codes[0].data,
            state.q8_second_scales[0].data,
            signed_cb[0].data,
            unsigned_cb[0].data,
        )
    else:
        moments = CpuMomentPair(
            state.fp32_first[0].data.copy(), state.fp32_second[0].data.copy()
        )
    var updated = _cpu_update_fp32_param_loop(
        param,
        grad,
        moments.first,
        moments.second,
        next_first_prod,
        next_second_prod,
        active,
        policy.scalars,
    )
    if status == 0:
        status = updated.status
    var finalized = _cpu_finalize_update_param_state(
        updated.first.take(),
        updated.second.take(),
        state,
        signed_cb,
        unsigned_cb,
        policy,
    )
    if status == 0:
        status = finalized.status
    next_slots.append(HostBufferSlot[DType.float32](updated.param.take()))
    next_states.append(finalized.state.take())
    return status


struct CpuOptimizerOps[dtype: DType](ModelOptimizerOps):
    """Host CPU ModelOptimizerOps over CpuComputeBackend[dtype]."""

    comptime Backend = CpuComputeBackend[Self.dtype]
    comptime U8 = HostBufferSlot[DType.uint8]
    comptime U64 = HostBufferSlot[DType.uint64]

    def __init__(out self):
        pass

    def upload_u8(
        mut self, mut backend: Self.Backend, values: List[UInt8]
    ) raises -> Self.U8:
        return Self.U8(values.copy())

    def upload_u64(
        mut self, mut backend: Self.Backend, values: List[UInt64]
    ) raises -> Self.U64:
        return Self.U64(values.copy())

    def upload_f32_words(
        mut self, mut backend: Self.Backend, words: List[UInt32]
    ) raises -> Self.Backend.F32:
        var values = List[Float32](capacity=len(words))
        for word in words:
            values.append(bitcast[DType.float32](word))
        return Self.Backend.F32(values^)

    def download_u8(
        mut self, mut backend: Self.Backend, mut buf: Self.U8
    ) raises -> List[UInt8]:
        return buf.data.copy()

    def download_u64(
        mut self, mut backend: Self.Backend, mut buf: Self.U64
    ) raises -> List[UInt64]:
        return buf.data.copy()

    def download_f32_words(
        mut self, mut backend: Self.Backend, mut buf: Self.Backend.F32
    ) raises -> List[UInt32]:
        var words = List[UInt32](capacity=len(buf.data))
        for val in buf.data:
            words.append(bitcast[DType.uint32](val))
        return words^

    def compute_parameter_fingerprint(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut template: Self.U8,
        offsets: List[Int],
    ) raises -> String:
        return cpu_compute_fingerprint_hex(masters, template.data, offsets)

    def compute_gradient_digest(
        mut self,
        mut backend: Self.Backend,
        mut gradients: List[ModelGradientBuffer[Self.Backend]],
        mut buffers: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
    ) raises -> String:
        return cpu_compute_gradient_digest_hex[Self.dtype](gradients, buffers)

    def apply_update(
        mut self,
        mut backend: CpuComputeBackend[Self.dtype],
        mut masters: ModelParameters[HostBufferSlot[DType.float32]],
        mut gradients: List[ModelGradientBuffer[CpuComputeBackend[Self.dtype]]],
        mut current: _CpuOptBuffers,
        request: _ResidentNumericalUpdateRequest,
        mut status: HostBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _CpuStepOut:
        var count = masters.slot_count()
        var next_slots = List[Self.Backend.F32](capacity=count)
        var next_states = List[
            ModelParameterOptimizerBuffers[Self.Backend.F32, Self.U8]
        ](capacity=count)
        var cohorts_out: _CpuCohortUpdate
        var next_masters: ModelParameters[Self.Backend.F32]
        var step_status: Int32
        try:
            backend.reset_status(status)
            if count != len(request.parameters) or count != len(
                current.parameter_states
            ):
                raise Error("optimizer:state_inventory_mismatch")
            cohorts_out = _cpu_advance_cohorts(current, request)
            step_status = cohorts_out.status
            for idx in range(count):
                var grad_idx = find_gradient_buffer_index(
                    gradients, request.parameters[idx].canonical_name
                )
                var p_st = _cpu_update_one_param(
                    masters.slot_ptr(idx)[].data,
                    gradients[grad_idx].values.data,
                    current.parameter_states[idx],
                    current.signed_codebook,
                    current.unsigned_codebook,
                    cohorts_out.first.value().data,
                    cohorts_out.second.value().data,
                    request.active_cohorts,
                    request.parameters[idx],
                    next_slots,
                    next_states,
                )
                if step_status == 0:
                    step_status = p_st
            next_masters = rebuild_model_parameters(
                next_slots^, len(masters.blocks), len(masters.output_bias) == 1
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        raise_optimizer_update_status_failure(step_status)
        return ModelOptimizerStepOutput[Self.Backend.F32, Self.U8, Self.U64](
            next_masters^,
            next_states^,
            cohorts_out.first.take(),
            cohorts_out.second.take(),
            cohorts_out.count.take(),
        )

    def apply_reset(
        mut self,
        mut backend: CpuComputeBackend[Self.dtype],
        mut masters: ModelParameters[HostBufferSlot[DType.float32]],
        mut current: _CpuOptBuffers,
        mut fingerprint_template: HostBufferSlot[DType.uint8],
        fingerprint_offsets: List[Int],
        request: _ResidentNumericalResetRequest,
        mut status: HostBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _CpuResetOut:
        try:
            backend.reset_status(status)
        except error:
            raise ModelExecutionFailure.execution(String(error))
        return cpu_apply_reset(
            masters,
            current,
            fingerprint_template.data,
            fingerprint_offsets,
            request,
        )
