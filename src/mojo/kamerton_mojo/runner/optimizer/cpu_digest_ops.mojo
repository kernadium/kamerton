"""Zero-copy streaming CPU fingerprint/gradient SHA-256 and parallel CRC32."""

from std.collections import Array, List
from std.memory import Pointer, bitcast
from std.sys import CompilationTarget

from kamerton_mojo.cryptography.sha256 import (
    _Sha256Stream,
    _array_digest_hex,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    find_gradient_buffer_index,
)
from kamerton_mojo.engine.cpu_compute_backend import (
    CpuComputeBackend,
    HostBufferSlot,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import ModelParameters
from kamerton_mojo.kernels.core.cpu_dispatch import (
    cpu_physical_workers,
    dispatch_cpu_ranges,
)
from kamerton_mojo.tensorpack.crc32 import (
    _crc32_host_raw_slice8,
    _crc32_shift_zeros,
)

comptime _CPU_CRC32_PARALLEL_MIN_BYTES = 65536

comptime _CpuOptBuffers = ModelOptimizerBuffers[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]


@always_inline
def _f32_le_bytes_ptr(
    values: List[Float32],
) -> Pointer[UInt8, ImmutAnyOrigin]:
    return (
        values.unsafe_ptr()
        .as_imm()
        .unsafe_bitcast[UInt8]()
        .unsafe_origin_cast[ImmutAnyOrigin]()
    )


def _stream_f32_le_bytes(
    mut stream: _Sha256Stream, values: List[Float32]
) raises:
    var count = len(values)
    if count == 0:
        return
    comptime if CompilationTarget.is_x86():
        stream.update_ptr(_f32_le_bytes_ptr(values), count * 4)
        _ = len(values)
        return
    var chunk = List[UInt8](length=4096, fill=UInt8(0))
    var fill = 0
    for idx in range(count):
        var bits = bitcast[DType.uint32](values[idx])
        chunk[fill] = UInt8(bits)
        chunk[fill + 1] = UInt8(bits >> UInt32(8))
        chunk[fill + 2] = UInt8(bits >> UInt32(16))
        chunk[fill + 3] = UInt8(bits >> UInt32(24))
        fill += 4
        if fill == 4096:
            stream.update(chunk, fill)
            fill = 0
    if fill > 0:
        stream.update(chunk, fill)


def cpu_crc32_f32_parallel(values: List[Float32]) -> UInt32:
    """Compute exact little-endian IEEE CRC-32 of FP32 tensor across cores."""
    var nbytes = len(values) * 4
    if nbytes == 0:
        return UInt32(0)
    comptime if CompilationTarget.is_x86():
        var ptr = _f32_le_bytes_ptr(values)
        if nbytes <= _CPU_CRC32_PARALLEL_MIN_BYTES:
            var rem = _crc32_host_raw_slice8(ptr, nbytes, UInt32(0xFFFFFFFF))
            _ = len(values)
            return rem ^ UInt32(0xFFFFFFFF)
        var tasks = cpu_physical_workers(nbytes)
        var chunk_crcs = List[UInt32](length=tasks, fill=UInt32(0))
        var chunk_lens = List[Int](length=tasks, fill=0)
        var crc_ptr = chunk_crcs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var len_ptr = chunk_lens.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def worker(
            task: Int, start: Int, stop: Int
        ) {imm ptr, imm crc_ptr, imm len_ptr}:
            var init = UInt32(0xFFFFFFFF) if task == 0 else UInt32(0)
            var span = stop - start
            crc_ptr.unsafe_offset(task)[] = _crc32_host_raw_slice8(
                ptr.unsafe_offset(start), span, init
            )
            len_ptr.unsafe_offset(task)[] = span

        _ = dispatch_cpu_ranges(worker, nbytes)
        _ = len(values)
        var acc = chunk_crcs[0]
        for idx in range(1, tasks):
            acc = _crc32_shift_zeros(acc, chunk_lens[idx]) ^ chunk_crcs[idx]
        return acc ^ UInt32(0xFFFFFFFF)
    var rem = UInt32(0xFFFFFFFF)
    var word_bytes = Array[UInt8, 4](fill=UInt8(0))
    var wb_ptr = (
        Pointer(to=word_bytes)
        .as_imm()
        .unsafe_bitcast[UInt8]()
        .unsafe_origin_cast[ImmutAnyOrigin]()
    )
    for idx in range(len(values)):
        var bits = bitcast[DType.uint32](values[idx])
        word_bytes[0] = UInt8(bits)
        word_bytes[1] = UInt8(bits >> UInt32(8))
        word_bytes[2] = UInt8(bits >> UInt32(16))
        word_bytes[3] = UInt8(bits >> UInt32(24))
        rem = _crc32_host_raw_slice8(wb_ptr, 4, rem)
    return rem ^ UInt32(0xFFFFFFFF)


def _sort_indices_by_offsets(offsets: List[Int]) -> List[Int]:
    var order = List[Int](capacity=len(offsets))
    for idx in range(len(offsets)):
        order.append(idx)
    for idx in range(1, len(order)):
        var key = order[idx]
        var key_off = offsets[key]
        var pos = idx
        while pos > 0 and offsets[order[pos - 1]] > key_off:
            order[pos] = order[pos - 1]
            pos -= 1
        order[pos] = key
    return order^


def _stream_fingerprint_digest(
    mut masters: ModelParameters[HostBufferSlot[DType.float32]],
    template: List[UInt8],
    offsets: List[Int],
    mut out_digest: Array[UInt8, 32],
) raises:
    var count = masters.slot_count()
    if count != len(offsets):
        raise Error("cpu_optimizer:parameter_inventory_mismatch")
    var order = _sort_indices_by_offsets(offsets)
    var tpl_len = len(template)
    var tpl_ptr = (
        template.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    )
    var stream = _Sha256Stream()
    var cursor = 0
    for pos in range(count):
        var idx = order[pos]
        var off = offsets[idx]
        ref slot_data = masters.slot_ptr(idx)[].data
        var nbytes = len(slot_data) * 4
        if off < cursor or off + nbytes > tpl_len:
            raise Error("cpu_optimizer:fingerprint_layout_invalid")
        if off > cursor:
            stream.update_ptr(tpl_ptr.unsafe_offset(cursor), off - cursor)
        _stream_f32_le_bytes(stream, slot_data)
        cursor = off + nbytes
    if cursor < tpl_len:
        stream.update_ptr(tpl_ptr.unsafe_offset(cursor), tpl_len - cursor)
    _ = len(template)
    stream.finish_into_array(out_digest)


struct _CpuGradientCrcs(Movable):
    var grad_indices: List[Int]
    var crcs: List[UInt32]

    def __init__(out self, var grad_indices: List[Int], var crcs: List[UInt32]):
        self.grad_indices = grad_indices^
        self.crcs = crcs^


def _compute_gradient_crcs[
    dtype: DType
](
    gradients: List[ModelGradientBuffer[CpuComputeBackend[dtype]]],
    buffers: _CpuOptBuffers,
) raises -> _CpuGradientCrcs:
    var count = len(buffers.parameter_states)
    if (
        len(gradients) != count
        or len(buffers.gradient_payload_offsets) != count
        or len(buffers.gradient_crc_offsets) != count
    ):
        raise Error("cpu_optimizer:gradient_inventory_mismatch")
    var grad_indices = List[Int](capacity=count)
    var crcs = List[UInt32](capacity=count)
    for param_idx in range(count):
        var name = buffers.parameter_states[param_idx].canonical_name
        var grad_idx = find_gradient_buffer_index(gradients, name)
        grad_indices.append(grad_idx)
        crcs.append(cpu_crc32_f32_parallel(gradients[grad_idx].values.data))
    return _CpuGradientCrcs(grad_indices^, crcs^)


def _stream_gradient_digest[
    dtype: DType
](
    gradients: List[ModelGradientBuffer[CpuComputeBackend[dtype]]],
    buffers: _CpuOptBuffers,
    grad_indices: List[Int],
    crcs: List[UInt32],
    mut out_digest: Array[UInt8, 32],
) raises:
    ref template = buffers.gradient_template.data
    var tpl_len = len(template)
    var tpl_ptr = (
        template.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    )
    var order = _sort_indices_by_offsets(buffers.gradient_payload_offsets)
    var stream = _Sha256Stream()
    var crc_buf = List[UInt8](length=4, fill=UInt8(0))
    var cursor = 0
    for pos in range(len(order)):
        var param_idx = order[pos]
        var crc_off = buffers.gradient_crc_offsets[param_idx]
        var payload_off = buffers.gradient_payload_offsets[param_idx]
        ref vals = gradients[grad_indices[param_idx]].values.data
        var nbytes = len(vals) * 4
        if (
            crc_off < cursor
            or crc_off + 4 > payload_off
            or payload_off + nbytes > tpl_len
        ):
            raise Error("cpu_optimizer:gradient_layout_invalid")
        if crc_off > cursor:
            stream.update_ptr(tpl_ptr.unsafe_offset(cursor), crc_off - cursor)
        var crc = crcs[param_idx]
        crc_buf[0] = UInt8(crc)
        crc_buf[1] = UInt8(crc >> UInt32(8))
        crc_buf[2] = UInt8(crc >> UInt32(16))
        crc_buf[3] = UInt8(crc >> UInt32(24))
        stream.update(crc_buf, 4)
        var gap = payload_off - (crc_off + 4)
        if gap > 0:
            stream.update_ptr(tpl_ptr.unsafe_offset(crc_off + 4), gap)
        _stream_f32_le_bytes(stream, vals)
        cursor = payload_off + nbytes
    if cursor < tpl_len:
        stream.update_ptr(tpl_ptr.unsafe_offset(cursor), tpl_len - cursor)
    _ = len(template)
    stream.finish_into_array(out_digest)


def cpu_stream_fingerprint_hex(
    mut masters: ModelParameters[HostBufferSlot[DType.float32]],
    template: List[UInt8],
    offsets: List[Int],
) raises -> String:
    var raw = Array[UInt8, 32](fill=UInt8(0))
    _stream_fingerprint_digest(masters, template, offsets, raw)
    return _array_digest_hex(raw)


def cpu_stream_gradient_digest_hex[
    dtype: DType
](
    gradients: List[ModelGradientBuffer[CpuComputeBackend[dtype]]],
    buffers: _CpuOptBuffers,
) raises -> String:
    var crc_pack = _compute_gradient_crcs[dtype](gradients, buffers)
    var raw = Array[UInt8, 32](fill=UInt8(0))
    _stream_gradient_digest[dtype](
        gradients, buffers, crc_pack.grad_indices, crc_pack.crcs, raw
    )
    return _array_digest_hex(raw)
