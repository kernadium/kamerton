"""Complete fp32 resident block fixture and independent CPU comparison."""

from std.memory import bitcast
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
)
from kamerton_mojo.engine.cpu_forward_ops import (
    cpu_residual_forward,
    cpu_rms_norm_forward,
    cpu_swiglu_forward,
)
from kamerton_mojo.engine.device_backend import BatchWidth
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
    enqueue_max_gpu_rms_norm,
    enqueue_max_gpu_swiglu,
)
from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _threads_per_block,
    enqueue_max_gpu_projection,
    enqueue_max_gpu_residual,
)
from kamerton_mojo.kernels.native_cpu_matrix_storage import (
    execute_cpu_projection_into,
)
from tests.max_gpu.max_gpu_host_buffer_support import (
    _copy_to_host_buffer,
    _result_storage_bits,
)


comptime _BATCH_SIZE = 2
comptime _MODEL_WIDTH = 2
comptime _INTERMEDIATE_WIDTH = 3


def _residual_values() -> List[Float32]:
    return [0.25, -0.5, 0.75, 0.125]


def _scale_values() -> List[Float32]:
    return [1.25, -0.75]


def _up_weight_values() -> List[Float32]:
    return [0.5, -0.25, -1.0, 0.75, 0.125, 1.5]


def _gate_weight_values() -> List[Float32]:
    return [-0.5, 0.25, 0.8, -1.25, 2.0, -0.75]


def _down_weight_values() -> List[Float32]:
    return [0.4, -0.6, 0.2, -0.3, 0.5, 0.7]


struct _BlockDeviceState(Movable):
    var matrix_workspace: _MaxGpuMatrixWorkspace
    var residual: DeviceBuffer[DType.float32]
    var scale: DeviceBuffer[DType.float32]
    var up_weight: DeviceBuffer[DType.float32]
    var gate_weight: DeviceBuffer[DType.float32]
    var down_weight: DeviceBuffer[DType.float32]
    var normalized: DeviceBuffer[DType.float32]
    var mean_square: DeviceBuffer[DType.float32]
    var inverse_root: DeviceBuffer[DType.float32]
    var up_projection: DeviceBuffer[DType.float32]
    var gate_projection: DeviceBuffer[DType.float32]
    var gated_activation: DeviceBuffer[DType.float32]
    var down_projection: DeviceBuffer[DType.float32]
    var next_residual: DeviceBuffer[DType.float32]
    var status: DeviceBuffer[DType.int32]

    def __init__(out self, context: DeviceContext) raises:
        var residual_count = _BATCH_SIZE * _MODEL_WIDTH
        var intermediate_count = _BATCH_SIZE * _INTERMEDIATE_WIDTH
        # Derived: all three projections need at most the larger row width.
        # State owns the reusable scratch through the existing terminal sync.
        var matrix_extent = max(residual_count, intermediate_count)
        self.matrix_workspace = _MaxGpuMatrixWorkspace(
            context=context,
            result_extent=matrix_extent,
            left_extent=matrix_extent,
        )
        self.residual = context.enqueue_create_buffer[DType.float32](
            residual_count
        )
        self.scale = context.enqueue_create_buffer[DType.float32](_MODEL_WIDTH)
        self.up_weight = context.enqueue_create_buffer[DType.float32](
            _INTERMEDIATE_WIDTH * _MODEL_WIDTH
        )
        self.gate_weight = context.enqueue_create_buffer[DType.float32](
            _INTERMEDIATE_WIDTH * _MODEL_WIDTH
        )
        self.down_weight = context.enqueue_create_buffer[DType.float32](
            _MODEL_WIDTH * _INTERMEDIATE_WIDTH
        )
        self.normalized = context.enqueue_create_buffer[DType.float32](
            residual_count
        )
        self.mean_square = context.enqueue_create_buffer[DType.float32](
            _BATCH_SIZE
        )
        self.inverse_root = context.enqueue_create_buffer[DType.float32](
            _BATCH_SIZE
        )
        self.up_projection = context.enqueue_create_buffer[DType.float32](
            intermediate_count
        )
        self.gate_projection = context.enqueue_create_buffer[DType.float32](
            intermediate_count
        )
        self.gated_activation = context.enqueue_create_buffer[DType.float32](
            intermediate_count
        )
        self.down_projection = context.enqueue_create_buffer[DType.float32](
            residual_count
        )
        self.next_residual = context.enqueue_create_buffer[DType.float32](
            residual_count
        )
        self.status = context.enqueue_create_buffer[DType.int32](1)


def _upload_inputs(context: DeviceContext, mut state: _BlockDeviceState) raises:
    var residual = context.enqueue_create_host_buffer[DType.float32](
        len(_residual_values())
    )
    var scale = context.enqueue_create_host_buffer[DType.float32](
        len(_scale_values())
    )
    var up_weight = context.enqueue_create_host_buffer[DType.float32](
        len(_up_weight_values())
    )
    var gate_weight = context.enqueue_create_host_buffer[DType.float32](
        len(_gate_weight_values())
    )
    var down_weight = context.enqueue_create_host_buffer[DType.float32](
        len(_down_weight_values())
    )
    var status = context.enqueue_create_host_buffer[DType.int32](1)
    context.synchronize()
    _copy_to_host_buffer(_residual_values(), residual)
    _copy_to_host_buffer(_scale_values(), scale)
    _copy_to_host_buffer(_up_weight_values(), up_weight)
    _copy_to_host_buffer(_gate_weight_values(), gate_weight)
    _copy_to_host_buffer(_down_weight_values(), down_weight)
    status[0] = 0
    context.enqueue_copy(dst_buf=state.residual, src_buf=residual)
    context.enqueue_copy(dst_buf=state.scale, src_buf=scale)
    context.enqueue_copy(dst_buf=state.up_weight, src_buf=up_weight)
    context.enqueue_copy(dst_buf=state.gate_weight, src_buf=gate_weight)
    context.enqueue_copy(dst_buf=state.down_weight, src_buf=down_weight)
    context.enqueue_copy(dst_buf=state.status, src_buf=status)
    context.synchronize()


def _scan(
    context: DeviceContext,
    mut values: DeviceBuffer[DType.float32],
    element_count: Int,
    mut status: DeviceBuffer[DType.int32],
    failure_code: Int32,
) raises:
    enqueue_max_gpu_finite_scan[DType.float32](
        context,
        values,
        element_count,
        status,
        failure_code,
    )


def _launch_normalization(
    context: DeviceContext,
    mut state: _BlockDeviceState,
    threads_per_block: Int,
) raises:
    enqueue_max_gpu_rms_norm[DType.float32](
        context,
        state.residual,
        state.scale,
        state.normalized,
        state.mean_square,
        state.inverse_root,
        _BATCH_SIZE,
        _MODEL_WIDTH,
        0.000001,
        threads_per_block,
    )
    _scan(context, state.mean_square, _BATCH_SIZE, state.status, 1)
    _scan(context, state.inverse_root, _BATCH_SIZE, state.status, 2)
    _scan(
        context,
        state.normalized,
        _BATCH_SIZE * _MODEL_WIDTH,
        state.status,
        3,
    )


def _launch_gated_path(
    context: DeviceContext,
    mut state: _BlockDeviceState,
    threads_per_block: Int,
) raises:
    var intermediate_count = _BATCH_SIZE * _INTERMEDIATE_WIDTH
    enqueue_max_gpu_projection[DType.float32](
        context=context,
        workspace=state.matrix_workspace,
        input_device=state.normalized,
        weight_device=state.up_weight,
        output_device=state.up_projection,
        output_rows=_BATCH_SIZE,
        shared_dimension=_MODEL_WIDTH,
        output_columns=_INTERMEDIATE_WIDTH,
    )
    _scan(context, state.up_projection, intermediate_count, state.status, 4)
    enqueue_max_gpu_projection[DType.float32](
        context=context,
        workspace=state.matrix_workspace,
        input_device=state.normalized,
        weight_device=state.gate_weight,
        output_device=state.gate_projection,
        output_rows=_BATCH_SIZE,
        shared_dimension=_MODEL_WIDTH,
        output_columns=_INTERMEDIATE_WIDTH,
    )
    _scan(context, state.gate_projection, intermediate_count, state.status, 5)
    enqueue_max_gpu_swiglu[DType.float32](
        context,
        state.up_projection,
        state.gate_projection,
        state.gated_activation,
        intermediate_count,
        threads_per_block,
    )
    _scan(
        context,
        state.gated_activation,
        intermediate_count,
        state.status,
        7,
    )


def _launch_block_tail(
    context: DeviceContext,
    mut state: _BlockDeviceState,
    threads_per_block: Int,
) raises:
    var residual_count = _BATCH_SIZE * _MODEL_WIDTH
    enqueue_max_gpu_projection[DType.float32](
        context=context,
        workspace=state.matrix_workspace,
        input_device=state.gated_activation,
        weight_device=state.down_weight,
        output_device=state.down_projection,
        output_rows=_BATCH_SIZE,
        shared_dimension=_INTERMEDIATE_WIDTH,
        output_columns=_MODEL_WIDTH,
    )
    _scan(context, state.down_projection, residual_count, state.status, 8)
    enqueue_max_gpu_residual[DType.float32](
        context,
        state.residual,
        state.down_projection,
        state.next_residual,
        residual_count,
        threads_per_block,
    )
    _scan(context, state.next_residual, residual_count, state.status, 9)


def _thread_count() raises -> Int:
    try:
        return _threads_per_block()
    except error:
        raise Error("unexpected_launch_geometry_refusal:" + error.identifier())


def _read_device_block_store(
    context: DeviceContext, mut buffer: DeviceBuffer[DType.float32]
) raises -> List[UInt64]:
    var host = context.enqueue_create_host_buffer[DType.float32](len(buffer))
    context.enqueue_copy(dst_buf=host, src_buf=buffer)
    context.synchronize()
    return _result_storage_bits(host, len(buffer))


def _device_block_stores() raises -> List[List[UInt64]]:
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("physical HIP device is unavailable")
    var state = _BlockDeviceState(context)
    _upload_inputs(context, state)
    var threads_per_block = _thread_count()
    _launch_normalization(context, state, threads_per_block)
    _launch_gated_path(context, state, threads_per_block)
    _launch_block_tail(context, state, threads_per_block)
    # Diagnostic custody: copy retained stores only after every numerical launch.
    # No observation is inserted between operators or into production execution.
    var stores = List[List[UInt64]]()
    stores.append(_read_device_block_store(context, state.mean_square))
    stores.append(_read_device_block_store(context, state.inverse_root))
    stores.append(_read_device_block_store(context, state.normalized))
    stores.append(_read_device_block_store(context, state.up_projection))
    stores.append(_read_device_block_store(context, state.gate_projection))
    stores.append(_read_device_block_store(context, state.gated_activation))
    stores.append(_read_device_block_store(context, state.down_projection))
    stores.append(_read_device_block_store(context, state.next_residual))
    var status = context.enqueue_create_host_buffer[DType.int32](1)
    context.enqueue_copy(dst_buf=status, src_buf=state.status)
    context.synchronize()
    if status[0] != 0:
        raise Error("nonfinite device store refusal:" + String(status[0]))
    return stores^


def _f32_storage_bits(values: List[Float32]) -> List[UInt64]:
    var out = List[UInt64](capacity=len(values))
    for val in values:
        out.append(UInt64(bitcast[DType.uint32](val)))
    return out^


def _cpu_project_fp32_checked(
    input_vals: List[Float32],
    weight: List[Float32],
    absent_bias: List[Float32],
    mut output: List[Float32],
    mut scratch: List[Float32],
    in_width: Int,
    out_width: Int,
) raises:
    try:
        execute_cpu_projection_into[DType.float32, DType.float32, True, False](
            input_vals,
            weight,
            absent_bias,
            output,
            scratch,
            _BATCH_SIZE,
            in_width,
            out_width,
        )
    except error:
        raise Error("unexpected_cpu_block_refusal:" + error.identifier())


def _cpu_block_stores() raises -> List[List[UInt64]]:
    var residual = _residual_values()
    var scale = _scale_values()
    var up_weight = _up_weight_values()
    var gate_weight = _gate_weight_values()
    var down_weight = _down_weight_values()
    var residual_count = _BATCH_SIZE * _MODEL_WIDTH
    var intermediate_count = _BATCH_SIZE * _INTERMEDIATE_WIDTH
    var normalized = List[Float32](length=residual_count, fill=Float32(0))
    var mean_sq = List[Float32](length=_BATCH_SIZE, fill=Float32(0))
    var inv_rms = List[Float32](length=_BATCH_SIZE, fill=Float32(0))
    var up = List[Float32](length=intermediate_count, fill=Float32(0))
    var gate = List[Float32](length=intermediate_count, fill=Float32(0))
    var gated = List[Float32](length=intermediate_count, fill=Float32(0))
    var down = List[Float32](length=residual_count, fill=Float32(0))
    var next_residual = List[Float32](length=residual_count, fill=Float32(0))
    var scratch = List[Float32](
        length=max(residual_count, intermediate_count), fill=Float32(0)
    )
    var absent_bias = List[Float32](length=1, fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(0))
    cpu_rms_norm_forward[DType.float32](
        residual,
        scale,
        normalized,
        mean_sq,
        inv_rms,
        BatchWidth(_BATCH_SIZE, _MODEL_WIDTH),
        Float32(0.000001),
        status,
    )
    _cpu_project_fp32_checked(
        normalized,
        up_weight,
        absent_bias,
        up,
        scratch,
        _MODEL_WIDTH,
        _INTERMEDIATE_WIDTH,
    )
    _cpu_project_fp32_checked(
        normalized,
        gate_weight,
        absent_bias,
        gate,
        scratch,
        _MODEL_WIDTH,
        _INTERMEDIATE_WIDTH,
    )
    cpu_swiglu_forward[DType.float32](
        up, gate, gated, intermediate_count, status
    )
    _cpu_project_fp32_checked(
        gated,
        down_weight,
        absent_bias,
        down,
        scratch,
        _INTERMEDIATE_WIDTH,
        _MODEL_WIDTH,
    )
    cpu_residual_forward[DType.float32](
        residual, down, next_residual, residual_count, status
    )
    if status[0] != Int32(0):
        raise Error("unexpected_cpu_block_refusal:" + String(status[0]))
    return [
        _f32_storage_bits(mean_sq),
        _f32_storage_bits(inv_rms),
        _f32_storage_bits(normalized),
        _f32_storage_bits(up),
        _f32_storage_bits(gate),
        _f32_storage_bits(gated),
        _f32_storage_bits(down),
        _f32_storage_bits(next_residual),
    ]
