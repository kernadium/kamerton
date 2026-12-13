"""Device-assembled framed digests hashed on host CPU threads via SHA-NI."""

from std.collections import List, Optional
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from kamerton_mojo.cryptography.sha256 import _sha256_ptr_hex
from kamerton_mojo.engine._internal.max_gpu_gradient_identity_adapter import (
    enqueue_max_gpu_gradient_payload_crc_chunked,
    max_gpu_crc_chunk_count,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_helpers import (
    GpuOptimizerTemps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    find_gradient_buffer_index,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    GpuBufferSlot,
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.max_gpu.max_gpu_sha256_launch import (
    enqueue_max_gpu_fingerprint_fp32_bytes,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import ModelParameters


struct GpuDigestScratch(Movable):
    """Reusable device and pinned-host buffers for framed digest assembly."""

    var fp_device: Optional[DeviceBuffer[DType.uint8]]
    var fp_host: Optional[HostBuffer[DType.uint8]]
    var grad_device: Optional[DeviceBuffer[DType.uint8]]
    var grad_host: Optional[HostBuffer[DType.uint8]]
    var crc_chunks: Optional[DeviceBuffer[DType.uint32]]
    var status_host: Optional[HostBuffer[DType.int32]]

    def __init__(out self):
        self.fp_device = Optional[DeviceBuffer[DType.uint8]]()
        self.fp_host = Optional[HostBuffer[DType.uint8]]()
        self.grad_device = Optional[DeviceBuffer[DType.uint8]]()
        self.grad_host = Optional[HostBuffer[DType.uint8]]()
        self.crc_chunks = Optional[DeviceBuffer[DType.uint32]]()
        self.status_host = Optional[HostBuffer[DType.int32]]()

    def ensure_fp(mut self, context: DeviceContext, byte_count: Int) raises:
        var alloc = max(1, byte_count)
        if not self.fp_device or len(self.fp_device.value()) != alloc:
            self.fp_device = Optional(
                context.enqueue_create_buffer[DType.uint8](alloc)
            )
        if not self.fp_host or len(self.fp_host.value()) != alloc:
            self.fp_host = Optional(
                context.enqueue_create_host_buffer[DType.uint8](alloc)
            )

    def ensure_grad(
        mut self, context: DeviceContext, byte_count: Int, max_chunks: Int
    ) raises:
        var alloc = max(1, byte_count)
        var chunk_alloc = max(1, max_chunks)
        if not self.grad_device or len(self.grad_device.value()) != alloc:
            self.grad_device = Optional(
                context.enqueue_create_buffer[DType.uint8](alloc)
            )
        if not self.grad_host or len(self.grad_host.value()) != alloc:
            self.grad_host = Optional(
                context.enqueue_create_host_buffer[DType.uint8](alloc)
            )
        if not self.crc_chunks or len(self.crc_chunks.value()) < chunk_alloc:
            self.crc_chunks = Optional(
                context.enqueue_create_buffer[DType.uint32](chunk_alloc)
            )

    def ensure_status_host(mut self, context: DeviceContext) raises:
        if not self.status_host:
            self.status_host = Optional(
                context.enqueue_create_host_buffer[DType.int32](1)
            )


def gpu_enqueue_fingerprint_message(
    context: DeviceContext,
    mut masters: ModelParameters[GpuBufferSlot[DType.float32]],
    mut template: DeviceBuffer[DType.uint8],
    offsets: List[Int],
    threads: Int,
    mut scratch: GpuDigestScratch,
) raises -> Int:
    """Assemble framed fingerprint message on GPU and enqueue D2H copy."""
    var count = masters.slot_count()
    if count != len(offsets):
        raise Error("max_gpu_optimizer:parameter_inventory_mismatch")
    var byte_count = len(template)
    scratch.ensure_fp(context, byte_count)
    if byte_count == 0:
        return 0
    ref msg_dev = scratch.fp_device.value()
    ref msg_host = scratch.fp_host.value()
    context.enqueue_copy(dst_buf=msg_dev, src_buf=template)
    for idx in range(count):
        enqueue_max_gpu_fingerprint_fp32_bytes(
            context,
            masters.slot_ptr(idx)[].buf,
            msg_dev,
            offsets[idx],
            threads,
        )
    context.enqueue_copy(dst_buf=msg_host, src_buf=msg_dev)
    return byte_count


def gpu_enqueue_gradient_message[
    dtype: DType
](
    context: DeviceContext,
    mut gradients: List[ModelGradientBuffer[MaxGpuComputeBackend[dtype]]],
    mut buffers: ModelOptimizerBuffers[
        GpuBufferSlot[DType.float32],
        GpuBufferSlot[DType.uint8],
        GpuBufferSlot[DType.uint64],
    ],
    threads: Int,
    mut scratch: GpuDigestScratch,
) raises -> Int:
    """Assemble framed gradient message + chunked CRC32 on GPU, enqueue D2H."""
    var count = len(buffers.parameter_states)
    if (
        len(gradients) != count
        or len(buffers.gradient_payload_offsets) != count
        or len(buffers.gradient_crc_offsets) != count
    ):
        raise Error("max_gpu_optimizer:gradient_inventory_mismatch")
    var max_chunks = 1
    var grad_indices = List[Int](capacity=count)
    for param_idx in range(count):
        var name = buffers.parameter_states[param_idx].canonical_name
        var grad_idx = find_gradient_buffer_index(gradients, name)
        grad_indices.append(grad_idx)
        var nbytes = len(gradients[grad_idx].values.buf) * 4
        var chunks = max_gpu_crc_chunk_count(nbytes)
        if chunks > max_chunks:
            max_chunks = chunks
    var byte_count = len(buffers.gradient_template.buf)
    scratch.ensure_grad(context, byte_count, max_chunks)
    if byte_count == 0:
        return 0
    ref msg_dev = scratch.grad_device.value()
    ref msg_host = scratch.grad_host.value()
    ref chunk_buf = scratch.crc_chunks.value()
    context.enqueue_copy(dst_buf=msg_dev, src_buf=buffers.gradient_template.buf)
    for param_idx in range(count):
        var grad_idx = grad_indices[param_idx]
        var payload_off = buffers.gradient_payload_offsets[param_idx]
        var crc_off = buffers.gradient_crc_offsets[param_idx]
        enqueue_max_gpu_fingerprint_fp32_bytes(
            context,
            gradients[grad_idx].values.buf,
            msg_dev,
            payload_off,
            threads,
        )
        enqueue_max_gpu_gradient_payload_crc_chunked(
            context,
            msg_dev,
            chunk_buf,
            payload_off,
            len(gradients[grad_idx].values.buf) * 4,
            crc_off,
            threads,
        )
    context.enqueue_copy(dst_buf=msg_host, src_buf=msg_dev)
    return byte_count


def gpu_sync_and_hash_fp(
    context: DeviceContext,
    byte_count: Int,
    mut scratch: GpuDigestScratch,
    var temps: GpuOptimizerTemps,
) raises -> String:
    context.synchronize()
    _ = temps^
    ref host = scratch.fp_host.value()
    var ptr = host.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    return _sha256_ptr_hex(ptr, byte_count)


def gpu_sync_and_hash_grad(
    context: DeviceContext,
    byte_count: Int,
    mut scratch: GpuDigestScratch,
    var temps: GpuOptimizerTemps,
) raises -> String:
    context.synchronize()
    _ = temps^
    ref host = scratch.grad_host.value()
    var ptr = host.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    return _sha256_ptr_hex(ptr, byte_count)


def gpu_sync_and_hash_fp_with_status(
    context: DeviceContext,
    byte_count: Int,
    mut status: DeviceBuffer[DType.int32],
    mut scratch: GpuDigestScratch,
    var temps: GpuOptimizerTemps,
) raises -> Tuple[Int32, String]:
    scratch.ensure_status_host(context)
    context.enqueue_copy(dst_buf=scratch.status_host.value(), src_buf=status)
    context.synchronize()
    var code = scratch.status_host.value()[0]
    _ = temps^
    ref host = scratch.fp_host.value()
    var ptr = host.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    return (code, _sha256_ptr_hex(ptr, byte_count))


def gpu_sync_status(
    context: DeviceContext,
    mut status: DeviceBuffer[DType.int32],
    mut scratch: GpuDigestScratch,
    var temps: GpuOptimizerTemps,
) raises -> Int32:
    """Synchronize queued GPU optimizer work and return the 4-byte status."""
    scratch.ensure_status_host(context)
    context.enqueue_copy(dst_buf=scratch.status_host.value(), src_buf=status)
    context.synchronize()
    var code = scratch.status_host.value()[0]
    _ = temps^
    return code
