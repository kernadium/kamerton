"""Ordered bfloat16 RMS device capture and independent CPU fixture."""

from std.memory import bitcast
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    HostBuffer,
)
from kamerton_mojo.engine.cpu_forward_ops import cpu_rms_norm_forward
from kamerton_mojo.engine.device_backend import BatchWidth
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
    enqueue_max_gpu_rms_norm,
)
from tests.max_gpu.max_gpu_host_buffer_support import (
    _bfloat16_result_storage_bits,
    _copy_bfloat16_bits_to_host_buffer,
    _result_storage_bits,
)
from tests.max_gpu.activation.max_gpu_activation_block_support import (
    _thread_count,
)
from tests.tensor_view_support import _bf16_bits_u16


struct _Bfloat16RmsResult(Movable):
    var normalized_storage_bits: List[UInt64]
    var mean_square_storage_bits: List[UInt64]
    var inverse_root_storage_bits: List[UInt64]
    var status: Int32
    var device_name: String
    var device_api: String
    var compile_target: String

    def __init__(
        out self,
        var normalized_storage_bits: List[UInt64],
        var mean_square_storage_bits: List[UInt64],
        var inverse_root_storage_bits: List[UInt64],
        status: Int32,
        device_name: String,
        device_api: String,
        compile_target: String,
    ):
        self.normalized_storage_bits = normalized_storage_bits^
        self.mean_square_storage_bits = mean_square_storage_bits^
        self.inverse_root_storage_bits = inverse_root_storage_bits^
        self.status = status
        self.device_name = device_name.copy()
        self.device_api = device_api.copy()
        self.compile_target = compile_target.copy()


def _bf16_bits(values: List[UInt64]) -> List[UInt16]:
    return _bf16_bits_u16(values)


def _capture_bfloat16_rms_result(
    context: DeviceContext,
    normalized: DeviceBuffer[DType.bfloat16],
    mean_square: DeviceBuffer[DType.float32],
    inverse_root: DeviceBuffer[DType.float32],
    status: DeviceBuffer[DType.int32],
    status_host: HostBuffer[DType.int32],
    batch_size: Int,
    element_count: Int,
) raises -> _Bfloat16RmsResult:
    var normalized_host = context.enqueue_create_host_buffer[DType.bfloat16](
        element_count
    )
    var mean_square_host = context.enqueue_create_host_buffer[DType.float32](
        batch_size
    )
    var inverse_root_host = context.enqueue_create_host_buffer[DType.float32](
        batch_size
    )
    context.enqueue_copy(dst_buf=normalized_host, src_buf=normalized)
    context.enqueue_copy(dst_buf=mean_square_host, src_buf=mean_square)
    context.enqueue_copy(dst_buf=inverse_root_host, src_buf=inverse_root)
    context.enqueue_copy(dst_buf=status_host, src_buf=status)
    context.synchronize()
    if status_host[0] != 0:
        return _Bfloat16RmsResult(
            List[UInt64](),
            List[UInt64](),
            List[UInt64](),
            status_host[0],
            context.name(),
            context.api(),
            String(DeviceContext.default_device_info.arch_name),
        )
    return _Bfloat16RmsResult(
        _bfloat16_result_storage_bits(normalized_host, element_count),
        _result_storage_bits(mean_square_host, batch_size),
        _result_storage_bits(inverse_root_host, batch_size),
        status_host[0],
        context.name(),
        context.api(),
        String(DeviceContext.default_device_info.arch_name),
    )


def _execute_bfloat16_rms(
    residual_storage_bits: List[UInt16],
    scale_storage_bits: List[UInt16],
    batch_size: Int,
    model_width: Int,
    rms_epsilon: Float32,
) raises -> _Bfloat16RmsResult:
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("physical HIP device is unavailable")
    var element_count = batch_size * model_width
    var residual_host = context.enqueue_create_host_buffer[DType.bfloat16](
        element_count
    )
    var scale_host = context.enqueue_create_host_buffer[DType.bfloat16](
        model_width
    )
    var status_host = context.enqueue_create_host_buffer[DType.int32](1)
    context.synchronize()
    _copy_bfloat16_bits_to_host_buffer(residual_storage_bits, residual_host)
    _copy_bfloat16_bits_to_host_buffer(scale_storage_bits, scale_host)
    status_host[0] = 0

    var residual = context.enqueue_create_buffer[DType.bfloat16](element_count)
    var scale = context.enqueue_create_buffer[DType.bfloat16](model_width)
    var normalized = context.enqueue_create_buffer[DType.bfloat16](
        element_count
    )
    var mean_square = context.enqueue_create_buffer[DType.float32](batch_size)
    var inverse_root = context.enqueue_create_buffer[DType.float32](batch_size)
    var status = context.enqueue_create_buffer[DType.int32](1)
    context.enqueue_copy(dst_buf=residual, src_buf=residual_host)
    context.enqueue_copy(dst_buf=scale, src_buf=scale_host)
    context.enqueue_copy(dst_buf=status, src_buf=status_host)
    enqueue_max_gpu_rms_norm[DType.bfloat16](
        context,
        residual,
        scale,
        normalized,
        mean_square,
        inverse_root,
        batch_size,
        model_width,
        rms_epsilon,
        _thread_count(),
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, mean_square, batch_size, status, 21
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, inverse_root, batch_size, status, 22
    )
    enqueue_max_gpu_finite_scan[DType.bfloat16](
        context, normalized, element_count, status, 23
    )

    return _capture_bfloat16_rms_result(
        context,
        normalized,
        mean_square,
        inverse_root,
        status,
        status_host,
        batch_size,
        element_count,
    )


def _cpu_bfloat16_rms(
    residual_storage_bits: List[UInt64],
    scale_storage_bits: List[UInt64],
    batch_size: UInt64,
    model_width: UInt64,
    rms_epsilon: Float64,
) raises -> _Bfloat16RmsResult:
    var elem_count = Int(batch_size * model_width)
    var residual = List[Scalar[DType.bfloat16]](capacity=elem_count)
    for bits in residual_storage_bits:
        residual.append(bitcast[DType.bfloat16](UInt16(bits)))
    var scale = List[Scalar[DType.bfloat16]](capacity=Int(model_width))
    for bits in scale_storage_bits:
        scale.append(bitcast[DType.bfloat16](UInt16(bits)))
    var normalized = List[Scalar[DType.bfloat16]](
        length=elem_count, fill=Scalar[DType.bfloat16](0)
    )
    var mean_sq = List[Float32](length=Int(batch_size), fill=Float32(0))
    var inv_rms = List[Float32](length=Int(batch_size), fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(0))
    cpu_rms_norm_forward[DType.bfloat16](
        residual,
        scale,
        normalized,
        mean_sq,
        inv_rms,
        BatchWidth(Int(batch_size), Int(model_width)),
        Float32(rms_epsilon),
        status,
    )
    if status[0] != Int32(0):
        raise Error("unexpected_cpu_bfloat16_rms_refusal:" + String(status[0]))
    var norm_bits = List[UInt64](capacity=elem_count)
    for val in normalized:
        norm_bits.append(UInt64(bitcast[DType.uint16](val)))
    var ms_bits = List[UInt64](capacity=Int(batch_size))
    var ir_bits = List[UInt64](capacity=Int(batch_size))
    for idx in range(Int(batch_size)):
        ms_bits.append(UInt64(bitcast[DType.uint32](mean_sq[idx])))
        ir_bits.append(UInt64(bitcast[DType.uint32](inv_rms[idx])))
    return _Bfloat16RmsResult(
        norm_bits^,
        ms_bits^,
        ir_bits^,
        Int32(0),
        "independent_cpu",
        "cpu",
        "host",
    )
