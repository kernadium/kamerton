"""Host CPU reset, validation, and digest coordination for CpuOptimizerOps."""

from std.collections import List

from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelParameterOptimizerBuffers,
    ModelResetStepOutput,
    STATUS_INVALID_FP32_STATE,
    raise_optimizer_reset_status_failure,
)
from kamerton_mojo.engine.cpu_compute_backend import (
    CpuComputeBackend,
    HostBufferSlot,
)
from kamerton_mojo.engine.device_backend import ModelExecutionFailure
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    rebuild_model_parameters,
)
from kamerton_mojo.kernels.core.cpu_dispatch import dispatch_cpu_ranges
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
    _ResidentParameterReset,
)
from kamerton_mojo.runner.optimizer.cpu_digest_ops import (
    cpu_stream_fingerprint_hex,
    cpu_stream_gradient_digest_hex,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    CpuMomentPair,
    cpu_decode_q8_moment_pair,
    cpu_encode_q8_moment,
    cpu_validate_cohort_products,
    cpu_validate_finite_f32,
    cpu_validate_fp32_second_moment,
    cpu_validate_q8_moment,
)


comptime _CpuOptBuffers = ModelOptimizerBuffers[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]


@fieldwise_init
struct CpuParamStateStatus(Movable):
    var status: Int32
    var state: Optional[
        ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ]
    ]


@fieldwise_init
struct _CpuCohortReset(Movable):
    var status: Int32
    var first: Optional[List[Float32]]
    var second: Optional[List[Float32]]


def cpu_compute_fingerprint_hex(
    mut masters: ModelParameters[HostBufferSlot[DType.float32]],
    template: List[UInt8],
    offsets: List[Int],
) raises -> String:
    return cpu_stream_fingerprint_hex(masters, template, offsets)


def cpu_compute_gradient_digest_hex[
    dtype: DType
](
    gradients: List[ModelGradientBuffer[CpuComputeBackend[dtype]]],
    buffers: _CpuOptBuffers,
) raises -> String:
    return cpu_stream_gradient_digest_hex[dtype](gradients, buffers)


def cpu_validate_param_moments(
    element_count: Int,
    state: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_cb: List[HostBufferSlot[DType.uint8]],
    unsigned_cb: List[HostBufferSlot[DType.uint8]],
    q8_invalid_status: Int32,
) raises -> Int32:
    if state.uses_blockwise_q8():
        state.validate_q8_inventory(element_count, signed_cb, unsigned_cb)
        var st1 = cpu_validate_q8_moment(
            state.q8_first_codes[0].data,
            state.q8_first_scales[0].data,
            Int32(0),
            q8_invalid_status,
        )
        if st1 != 0:
            return st1
        return cpu_validate_q8_moment(
            state.q8_second_codes[0].data,
            state.q8_second_scales[0].data,
            Int32(1),
            q8_invalid_status,
        )
    state.validate_fp32_inventory(element_count)
    var st1 = cpu_validate_finite_f32(state.fp32_first[0].data)
    if st1 != 0:
        return st1
    return cpu_validate_fp32_second_moment(
        state.fp32_second[0].data, STATUS_INVALID_FP32_STATE
    )


def _cpu_reset_q8_decode_pair(
    item: _ResidentParameterReset,
    prior: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_bytes: List[UInt8],
    unsigned_bytes: List[UInt8],
) -> CpuMomentPair:
    var decoded = cpu_decode_q8_moment_pair(
        item.element_count,
        prior.q8_first_codes[0].data,
        prior.q8_first_scales[0].data,
        prior.q8_second_codes[0].data,
        prior.q8_second_scales[0].data,
        signed_bytes,
        unsigned_bytes,
    )
    return _cpu_reset_fp32_moment_pair(
        decoded.first, decoded.second, item.selected
    )


def _cpu_reset_fp32_param_values(
    prior_param: List[Float32],
    replacements: List[Float32],
    selected: List[UInt8],
) -> List[Float32]:
    var count = len(prior_param)
    var next_p = List[Float32](length=count, fill=Float32(0))
    if count == 0:
        return next_p^
    var pr_ptr = prior_param.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var rp_ptr = replacements.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var sl_ptr = selected.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var np_ptr = next_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {imm pr_ptr, imm rp_ptr, imm sl_ptr, imm np_ptr}:
        for idx in range(start, stop):
            np_ptr.unsafe_offset(idx)[] = (
                rp_ptr.unsafe_offset(idx)[] if sl_ptr.unsafe_offset(idx)[]
                != 0 else pr_ptr.unsafe_offset(idx)[]
            )

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(prior_param)
    _ = len(replacements)
    _ = len(selected)
    return next_p^


def _cpu_reset_fp32_moment_pair(
    prior_first: List[Float32],
    prior_second: List[Float32],
    selected: List[UInt8],
) -> CpuMomentPair:
    var count = len(prior_first)
    var next_m1 = List[Float32](length=count, fill=Float32(0))
    var next_m2 = List[Float32](length=count, fill=Float32(0))
    if count == 0:
        return CpuMomentPair(next_m1^, next_m2^)
    var p1_ptr = prior_first.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var p2_ptr = prior_second.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var sl_ptr = selected.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var o1_ptr = next_m1.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var o2_ptr = next_m2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {imm p1_ptr, imm p2_ptr, imm sl_ptr, imm o1_ptr, imm o2_ptr}:
        for idx in range(start, stop):
            if sl_ptr.unsafe_offset(idx)[] == 0:
                o1_ptr.unsafe_offset(idx)[] = p1_ptr.unsafe_offset(idx)[]
                o2_ptr.unsafe_offset(idx)[] = p2_ptr.unsafe_offset(idx)[]

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(prior_first)
    _ = len(prior_second)
    _ = len(selected)
    return CpuMomentPair(next_m1^, next_m2^)


def _cpu_reset_q8_moment_pair(
    item: _ResidentParameterReset,
    prior: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_bytes: List[UInt8],
    unsigned_bytes: List[UInt8],
) -> CpuParamStateStatus:
    var decoded = _cpu_reset_q8_decode_pair(
        item, prior, signed_bytes, unsigned_bytes
    )
    var enc1 = cpu_encode_q8_moment(
        decoded.first,
        prior.q8_first_codes[0].data,
        prior.q8_first_scales[0].data,
        signed_bytes,
        item.touched_blocks,
        Int32(0),
        STATUS_INVALID_FP32_STATE,
    )
    var enc2 = cpu_encode_q8_moment(
        decoded.second,
        prior.q8_second_codes[0].data,
        prior.q8_second_scales[0].data,
        unsigned_bytes,
        item.touched_blocks,
        Int32(1),
        STATUS_INVALID_FP32_STATE,
    )
    var code = enc1.status if enc1.status != 0 else enc2.status
    return CpuParamStateStatus(
        code,
        Optional(
            ModelParameterOptimizerBuffers[
                HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
            ](
                item.canonical_name,
                enc1.codes.take(),
                enc1.scales.take(),
                enc2.codes.take(),
                enc2.scales.take(),
            )
        ),
    )


def _cpu_reset_one_param(
    prior_param: List[Float32],
    prior_state: ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ],
    signed_cb: List[HostBufferSlot[DType.uint8]],
    unsigned_cb: List[HostBufferSlot[DType.uint8]],
    item: _ResidentParameterReset,
    mut next_slots: List[HostBufferSlot[DType.float32]],
    mut next_states: List[
        ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ]
    ],
) raises -> Int32:
    var count = len(prior_param)
    if (
        prior_state.canonical_name != item.canonical_name
        or count != item.element_count
        or prior_state.uses_blockwise_q8() != item.uses_q8
    ):
        raise Error("optimizer:state_inventory_mismatch")
    var status = cpu_validate_finite_f32(prior_param)
    var mom_st = cpu_validate_param_moments(
        count, prior_state, signed_cb, unsigned_cb, STATUS_INVALID_FP32_STATE
    )
    if status == 0:
        status = mom_st
    var next_p = _cpu_reset_fp32_param_values(
        prior_param, item.replacements, item.selected
    )
    next_slots.append(HostBufferSlot[DType.float32](next_p^))
    if item.uses_q8:
        var q8_res = _cpu_reset_q8_moment_pair(
            item, prior_state, signed_cb[0].data, unsigned_cb[0].data
        )
        if status == 0:
            status = q8_res.status
        next_states.append(q8_res.state.take())
        return status
    var moments = _cpu_reset_fp32_moment_pair(
        prior_state.fp32_first[0].data,
        prior_state.fp32_second[0].data,
        item.selected,
    )
    next_states.append(moments^.into_fp32_state(item.canonical_name))
    return status


def cpu_validate_cohort_inventory(
    current: _CpuOptBuffers, cohorts: Int
) raises -> Int32:
    if (
        len(current.first_beta_products.data) != cohorts
        or len(current.second_beta_products.data) != cohorts
        or len(current.update_count.data) != 1
    ):
        raise Error("optimizer:state_inventory_mismatch")
    var status = cpu_validate_cohort_products(
        current.first_beta_products.data, STATUS_INVALID_FP32_STATE
    )
    if status == 0:
        status = cpu_validate_cohort_products(
            current.second_beta_products.data, STATUS_INVALID_FP32_STATE
        )
    return status


def _cpu_reset_cohorts(
    current: _CpuOptBuffers, cohort_mask: List[UInt8]
) raises -> _CpuCohortReset:
    var cohorts = len(cohort_mask)
    var status = cpu_validate_cohort_inventory(current, cohorts)
    var next_first = List[Float32](capacity=cohorts)
    var next_second = List[Float32](capacity=cohorts)
    for idx in range(cohorts):
        var do_reset = cohort_mask[idx] != 0
        next_first.append(
            Float32(1) if do_reset else current.first_beta_products.data[idx]
        )
        next_second.append(
            Float32(1) if do_reset else current.second_beta_products.data[idx]
        )
    return _CpuCohortReset(
        status, Optional(next_first^), Optional(next_second^)
    )


def cpu_apply_reset(
    mut masters: ModelParameters[HostBufferSlot[DType.float32]],
    mut current: _CpuOptBuffers,
    fingerprint_template: List[UInt8],
    fingerprint_offsets: List[Int],
    request: _ResidentNumericalResetRequest,
) raises ModelExecutionFailure -> ModelResetStepOutput[
    HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
]:
    var count = masters.slot_count()
    var status: Int32
    var cohorts_res: _CpuCohortReset
    var next_slots = List[HostBufferSlot[DType.float32]](capacity=count)
    var next_states = List[
        ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ]
    ](capacity=count)
    var next_masters: ModelParameters[HostBufferSlot[DType.float32]]
    var next_fp: String
    try:
        if count != len(request.parameters) or count != len(
            current.parameter_states
        ):
            raise Error("optimizer:state_inventory_mismatch")
        cohorts_res = _cpu_reset_cohorts(current, request.cohort_mask)
        status = cohorts_res.status
        var selected_total = UInt64(0)
        for idx in range(count):
            var p_st = _cpu_reset_one_param(
                masters.slot_ptr(idx)[].data,
                current.parameter_states[idx],
                current.signed_codebook,
                current.unsigned_codebook,
                request.parameters[idx],
                next_slots,
                next_states,
            )
            if status == 0:
                status = p_st
            selected_total += request.parameters[idx].selected_element_count
        if selected_total != request.expected_selected_element_count:
            raise Error("optimizer:reset_selection_count_mismatch")
        next_masters = rebuild_model_parameters(
            next_slots^, len(masters.blocks), len(masters.output_bias) == 1
        )
        next_fp = cpu_compute_fingerprint_hex(
            next_masters, fingerprint_template, fingerprint_offsets
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))
    raise_optimizer_reset_status_failure(status)
    return ModelResetStepOutput[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ](
        next_masters^,
        next_states^,
        HostBufferSlot[DType.float32](cohorts_res.first.take()),
        HostBufferSlot[DType.float32](cohorts_res.second.take()),
        next_fp,
    )
