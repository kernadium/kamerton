"""Physical-core parallel CPU validators, Q8 codecs, and byte writers."""

from std.collections import Array, List
from std.math import isfinite
from std.memory import Pointer, bitcast

from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelParameterOptimizerBuffers,
    Q8_BLOCK_SIZE,
    q8_scale_count,
)
from kamerton_mojo.engine.cpu_compute_backend import HostBufferSlot
from kamerton_mojo.engine.device_backend import STATUS_NON_FINITE
from kamerton_mojo.kernels.core.cpu_dispatch import (
    cpu_physical_workers,
    dispatch_cpu_ranges,
)
from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
    _adamw32_values,
)
from kamerton_mojo.optimizer.q8.q8_element import (
    _Q8_FP32_MAGNITUDE_MASK,
    _Q8_FP32_SIGN_BIT,
    _Q8_INVALID_SCALE_BITS,
    _Q8WordCodebook,
    _decode_q8_element,
    _encode_q8_value,
    _q8_is_endpoint_code,
    _q8_magnitude_bits,
    _q8_scale_word_is_valid,
    _q8_zero_code,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentUpdateScalars,
)


@fieldwise_init
struct CpuEncodedQ8Moment(Movable):
    """Encoded Q8 codes, block scales, and closed validation status."""

    var status: Int32
    var codes: Optional[HostBufferSlot[DType.uint8]]
    var scales: Optional[HostBufferSlot[DType.float32]]


@fieldwise_init
struct CpuMomentPair(Movable):
    """Decoded or reset FP32 first and second moment buffers."""

    var first: List[Float32]
    var second: List[Float32]

    def into_fp32_state(
        deinit self, canonical_name: String
    ) -> ModelParameterOptimizerBuffers[
        HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
    ]:
        return ModelParameterOptimizerBuffers[
            HostBufferSlot[DType.float32], HostBufferSlot[DType.uint8]
        ](
            canonical_name,
            HostBufferSlot[DType.float32](self.first^),
            HostBufferSlot[DType.float32](self.second^),
        )


def cpu_first_nonzero_status(statuses: List[Int32]) -> Int32:
    """Return lowest-task-order nonzero status, preserving sequential precedence."""

    for idx in range(len(statuses)):
        if statuses[idx] != 0:
            return statuses[idx]
    return Int32(0)


def cpu_unpack_q8_codebook(bytes: List[UInt8]) -> _Q8WordCodebook:
    var words = Array[UInt32, 256](fill=UInt32(0))
    for code in range(256):
        var off = 4 * code
        words[code] = (
            UInt32(bytes[off])
            | (UInt32(bytes[off + 1]) << UInt32(8))
            | (UInt32(bytes[off + 2]) << UInt32(16))
            | (UInt32(bytes[off + 3]) << UInt32(24))
        )
    return _Q8WordCodebook(words^)


def cpu_write_f32_le_bytes(
    mut message: List[UInt8], values: List[Float32], offset: Int
):
    var count = len(values)
    if count == 0:
        return
    var src_ptr = values.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var dst_ptr = message.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {imm src_ptr, imm dst_ptr, imm offset}:
        for idx in range(start, stop):
            var bits = bitcast[DType.uint32](src_ptr.unsafe_offset(idx)[])
            var pos = offset + idx * 4
            dst_ptr.unsafe_offset(pos)[] = UInt8(bits & UInt32(0xFF))
            dst_ptr.unsafe_offset(pos + 1)[] = UInt8(
                (bits >> UInt32(8)) & UInt32(0xFF)
            )
            dst_ptr.unsafe_offset(pos + 2)[] = UInt8(
                (bits >> UInt32(16)) & UInt32(0xFF)
            )
            dst_ptr.unsafe_offset(pos + 3)[] = UInt8(
                (bits >> UInt32(24)) & UInt32(0xFF)
            )

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(values)
    _ = len(message)


def _cpu_scan_f32[
    CheckFn: def(Float32) -> Int32
](values: List[Float32], check: CheckFn) -> Int32:
    var count = len(values)
    if count == 0:
        return Int32(0)
    var tasks = cpu_physical_workers(count)
    var task_status = List[Int32](length=tasks, fill=Int32(0))
    var src_ptr = values.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var st_ptr = task_status.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {imm src_ptr, imm st_ptr, imm check}:
        for idx in range(start, stop):
            var st = check(src_ptr.unsafe_offset(idx)[])
            if st != 0:
                st_ptr.unsafe_offset(task)[] = st
                return

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(values)
    return cpu_first_nonzero_status(task_status)


def cpu_validate_finite_f32(values: List[Float32]) -> Int32:
    def check(val: Float32) -> Int32:
        return Int32(0) if isfinite(val) else STATUS_NON_FINITE

    return _cpu_scan_f32(values, check)


def cpu_validate_fp32_second_moment(
    values: List[Float32], invalid_status: Int32
) -> Int32:
    def check(val: Float32) {imm invalid_status} -> Int32:
        if not isfinite(val):
            return STATUS_NON_FINITE
        var bits = bitcast[DType.uint32](val)
        if (bits & _Q8_FP32_SIGN_BIT) != 0 and (
            bits & _Q8_FP32_MAGNITUDE_MASK
        ) != 0:
            return invalid_status
        return Int32(0)

    return _cpu_scan_f32(values, check)


def cpu_validate_cohort_products(
    values: List[Float32], invalid_status: Int32
) -> Int32:
    def check(val: Float32) {imm invalid_status} -> Int32:
        if not isfinite(val):
            return STATUS_NON_FINITE
        var bits = bitcast[DType.uint32](val)
        if (bits & _Q8_FP32_SIGN_BIT) != 0 or val > Float32(1):
            return invalid_status
        return Int32(0)

    return _cpu_scan_f32(values, check)


def _cpu_validate_q8_block(
    block_idx: Int,
    count: Int,
    second_moment: Int32,
    invalid_status: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_ptr: Pointer[Float32, ImmutAnyOrigin],
) -> Int32:
    var start = block_idx * Q8_BLOCK_SIZE
    var stop = min(start + Q8_BLOCK_SIZE, count)
    var scale_bits = bitcast[DType.uint32](
        scales_ptr.unsafe_offset(block_idx)[]
    )
    if not _q8_scale_word_is_valid(scale_bits):
        return invalid_status
    if scale_bits == 0:
        var zero_code = _q8_zero_code(second_moment)
        for idx in range(start, stop):
            if codes_ptr.unsafe_offset(idx)[] != zero_code:
                return invalid_status
        return Int32(0)
    for idx in range(start, stop):
        if _q8_is_endpoint_code(codes_ptr.unsafe_offset(idx)[], second_moment):
            return Int32(0)
    return invalid_status


def cpu_validate_q8_moment(
    codes: List[UInt8],
    scales: List[Float32],
    second_moment: Int32,
    invalid_status: Int32,
) -> Int32:
    var count = len(codes)
    var num_blocks = len(scales)
    if num_blocks == 0:
        return Int32(0)
    var tasks = cpu_physical_workers(num_blocks)
    var task_status = List[Int32](length=tasks, fill=Int32(0))
    var codes_ptr = codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var scales_ptr = scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var st_ptr = task_status.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, blk_start: Int, blk_stop: Int
    ) {
        imm codes_ptr,
        imm scales_ptr,
        imm st_ptr,
        imm count,
        imm second_moment,
        imm invalid_status,
    }:
        for block_idx in range(blk_start, blk_stop):
            var st = _cpu_validate_q8_block(
                block_idx,
                count,
                second_moment,
                invalid_status,
                codes_ptr,
                scales_ptr,
            )
            if st != 0:
                st_ptr.unsafe_offset(task)[] = st
                return

    _ = dispatch_cpu_ranges(worker, num_blocks)
    _ = len(codes)
    _ = len(scales)
    return cpu_first_nonzero_status(task_status)


def _cpu_encode_q8_block(
    block_idx: Int,
    count: Int,
    second_moment: Int32,
    invalid_status: Int32,
    log_ptr: Pointer[Float32, ImmutAnyOrigin],
    pc_ptr: Pointer[UInt8, ImmutAnyOrigin],
    ps_ptr: Pointer[Float32, ImmutAnyOrigin],
    cb_ptr: Pointer[_Q8WordCodebook, MutAnyOrigin],
    oc_ptr: Pointer[UInt8, MutAnyOrigin],
    os_ptr: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    var start = block_idx * Q8_BLOCK_SIZE
    var stop = min(start + Q8_BLOCK_SIZE, count)
    var max_mag = UInt32(0)
    for idx in range(start, stop):
        var mag = _q8_magnitude_bits(
            log_ptr.unsafe_offset(idx)[], second_moment
        )
        if mag > max_mag:
            max_mag = mag
    if max_mag == _Q8_INVALID_SCALE_BITS:
        os_ptr.unsafe_offset(block_idx)[] = ps_ptr.unsafe_offset(block_idx)[]
        for idx in range(start, stop):
            oc_ptr.unsafe_offset(idx)[] = pc_ptr.unsafe_offset(idx)[]
        return invalid_status
    os_ptr.unsafe_offset(block_idx)[] = bitcast[DType.float32](max_mag)
    for idx in range(start, stop):
        oc_ptr.unsafe_offset(idx)[] = _encode_q8_value(
            log_ptr.unsafe_offset(idx)[], max_mag, second_moment, cb_ptr[]
        )
    return Int32(0)


def cpu_encode_q8_moment(
    logical: List[Float32],
    prior_codes: List[UInt8],
    prior_scales: List[Float32],
    codebook_bytes: List[UInt8],
    touched: List[UInt8],
    second_moment: Int32,
    invalid_status: Int32,
) -> CpuEncodedQ8Moment:
    var count = len(logical)
    var scales_len = q8_scale_count(count)
    var out_codes = List[UInt8](length=count, fill=UInt8(0))
    var out_scales = List[Float32](length=scales_len, fill=Float32(0))
    if scales_len == 0:
        return CpuEncodedQ8Moment(
            Int32(0),
            Optional(HostBufferSlot[DType.uint8](out_codes^)),
            Optional(HostBufferSlot[DType.float32](out_scales^)),
        )
    var codebook = cpu_unpack_q8_codebook(codebook_bytes)
    var tasks = cpu_physical_workers(scales_len)
    var task_status = List[Int32](length=tasks, fill=Int32(0))
    var log_ptr = logical.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var pc_ptr = prior_codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var ps_ptr = prior_scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var tch_ptr = touched.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var cb_ptr = Pointer(to=codebook).unsafe_origin_cast[MutAnyOrigin]()
    var oc_ptr = out_codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var os_ptr = out_scales.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var st_ptr = task_status.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, blk_start: Int, blk_stop: Int
    ) {
        imm log_ptr,
        imm pc_ptr,
        imm ps_ptr,
        imm tch_ptr,
        imm cb_ptr,
        imm oc_ptr,
        imm os_ptr,
        imm st_ptr,
        imm count,
        imm second_moment,
        imm invalid_status,
    }:
        for block_idx in range(blk_start, blk_stop):
            if tch_ptr.unsafe_offset(block_idx)[] == 0:
                var start = block_idx * Q8_BLOCK_SIZE
                var stop = min(start + Q8_BLOCK_SIZE, count)
                os_ptr.unsafe_offset(block_idx)[] = ps_ptr.unsafe_offset(
                    block_idx
                )[]
                for idx in range(start, stop):
                    oc_ptr.unsafe_offset(idx)[] = pc_ptr.unsafe_offset(idx)[]
                continue
            var st = _cpu_encode_q8_block(
                block_idx,
                count,
                second_moment,
                invalid_status,
                log_ptr,
                pc_ptr,
                ps_ptr,
                cb_ptr,
                oc_ptr,
                os_ptr,
            )
            if st != 0 and st_ptr.unsafe_offset(task)[] == 0:
                st_ptr.unsafe_offset(task)[] = st

    _ = dispatch_cpu_ranges(worker, scales_len)
    _ = len(logical) + len(prior_codes) + len(prior_scales) + len(touched)
    _ = codebook^
    return CpuEncodedQ8Moment(
        cpu_first_nonzero_status(task_status),
        Optional(HostBufferSlot[DType.uint8](out_codes^)),
        Optional(HostBufferSlot[DType.float32](out_scales^)),
    )


def cpu_decode_q8_moment_pair(
    count: Int,
    first_codes: List[UInt8],
    first_scales: List[Float32],
    second_codes: List[UInt8],
    second_scales: List[Float32],
    signed_bytes: List[UInt8],
    unsigned_bytes: List[UInt8],
) -> CpuMomentPair:
    var first_in = List[Float32](length=count, fill=Float32(0))
    var second_in = List[Float32](length=count, fill=Float32(0))
    if count == 0:
        return CpuMomentPair(first_in^, second_in^)
    var signed_cb = cpu_unpack_q8_codebook(signed_bytes)
    var unsigned_cb = cpu_unpack_q8_codebook(unsigned_bytes)
    var fc_ptr = first_codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var fs_ptr = first_scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var sc_ptr = second_codes.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var ss_ptr = second_scales.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var scb_ptr = Pointer(to=signed_cb).unsafe_origin_cast[MutAnyOrigin]()
    var ucb_ptr = Pointer(to=unsigned_cb).unsafe_origin_cast[MutAnyOrigin]()
    var o1_ptr = first_in.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var o2_ptr = second_in.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, stop: Int
    ) {
        imm fc_ptr,
        imm fs_ptr,
        imm sc_ptr,
        imm ss_ptr,
        imm scb_ptr,
        imm ucb_ptr,
        imm o1_ptr,
        imm o2_ptr,
    }:
        for idx in range(start, stop):
            var blk = idx // Q8_BLOCK_SIZE
            o1_ptr.unsafe_offset(idx)[] = _decode_q8_element(
                fc_ptr.unsafe_offset(idx)[],
                fs_ptr.unsafe_offset(blk)[],
                scb_ptr[],
            )
            o2_ptr.unsafe_offset(idx)[] = _decode_q8_element(
                sc_ptr.unsafe_offset(idx)[],
                ss_ptr.unsafe_offset(blk)[],
                ucb_ptr[],
            )

    _ = dispatch_cpu_ranges(worker, count)
    _ = len(first_codes)
    _ = len(first_scales)
    _ = len(second_codes)
    _ = len(second_scales)
    _ = signed_cb^
    _ = unsigned_cb^
    return CpuMomentPair(first_in^, second_in^)


struct CpuUpdatedParam(Movable):
    var status: Int32
    var param: Optional[List[Float32]]
    var first: Optional[List[Float32]]
    var second: Optional[List[Float32]]

    def __init__(
        out self,
        status: Int32,
        var param: List[Float32],
        var first: List[Float32],
        var second: List[Float32],
    ):
        self.status = status
        self.param = Optional(param^)
        self.first = Optional(first^)
        self.second = Optional(second^)


@always_inline
def cpu_cohort_index(
    logical_index: Int, scalars: _ResidentUpdateScalars
) -> Int:
    var offset = logical_index
    if scalars.cohort_mapping == 1:
        offset = logical_index // scalars.cohort_stride
    elif scalars.cohort_mapping == 2:
        offset = logical_index % scalars.cohort_stride
    return scalars.cohort_base + offset


@always_inline
def cpu_update_one_element(
    idx: Int,
    hyper: _AdamW32Hyperparameters,
    elem: _AdamW32Element,
    is_active: UInt8,
    np_ptr: Pointer[Float32, MutAnyOrigin],
    n1_ptr: Pointer[Float32, MutAnyOrigin],
    n2_ptr: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    if is_active == 0:
        np_ptr.unsafe_offset(idx)[] = elem.parameter
        n1_ptr.unsafe_offset(idx)[] = elem.first_moment
        n2_ptr.unsafe_offset(idx)[] = elem.second_moment
        return Int32(0) if isfinite(elem.parameter) else STATUS_NON_FINITE
    var vals = _adamw32_values(elem, hyper)
    if not vals.all_intermediates_finite:
        np_ptr.unsafe_offset(idx)[] = elem.parameter
        n1_ptr.unsafe_offset(idx)[] = elem.first_moment
        n2_ptr.unsafe_offset(idx)[] = elem.second_moment
        return STATUS_NON_FINITE
    np_ptr.unsafe_offset(idx)[] = vals.parameter
    n1_ptr.unsafe_offset(idx)[] = vals.first
    n2_ptr.unsafe_offset(idx)[] = vals.second
    return Int32(0)
