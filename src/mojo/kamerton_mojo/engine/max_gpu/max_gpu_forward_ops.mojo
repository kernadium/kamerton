"""MAX GPU backend state and forward kernel helpers for MaxGpuComputeBackend."""

from std.collections import List
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
)
from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ProjectionShape,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    _enqueue_projection_and_scan,
    _enqueue_residual_and_scan,
    _enqueue_rms_norm_and_scans,
    _enqueue_swiglu_and_scan,
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _thread_count,
    enqueue_max_gpu_biased_projection,
    enqueue_max_gpu_round_fp32_to_bf16,
)
from kamerton_mojo.engine.model_program.model_program import (
    _ModelWorkingExtents,
    _model_working_extents,
)
from kamerton_mojo.engine.storage_bytes import extract_storage_bits


struct _GpuBackendState[dtype: DType](Movable):
    """Device context, GEMM workspace, pinned IO, and reusable CE temporaries."""

    var context: DeviceContext
    var workspace: _MaxGpuMatrixWorkspace
    var threads: Int
    var input_host: HostBuffer[DType.float32]
    var output_host: HostBuffer[Self.dtype]
    var status_host: HostBuffer[DType.int32]
    var ce_exponentials: DeviceBuffer[DType.float32]
    var ce_row_loss: DeviceBuffer[DType.float32]

    def __init__(
        out self,
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
        device_ordinal: Int,
        device_api: String,
    ) raises:
        if device_ordinal != 0 or device_api != "hip":
            raise Error("max_gpu_backend:unsupported_device")
        var threads = _thread_count()
        var context = open_max_gpu_device_context(
            device_id=device_ordinal, api=device_api
        )
        if context.api() != "hip":
            raise Error("max_gpu_backend:unsupported_backend")
        var working: _ModelWorkingExtents
        try:
            working = _model_working_extents(model, workload)
        except error:
            raise Error("max_gpu_backend:" + error.identifier())
        var workspace = _MaxGpuMatrixWorkspace(
            context, working.matrix_result, working.transposed_left
        )
        var batch = Int(workload.batch_size())
        var out_count = batch * Int(model.output_width())
        var input_host = context.enqueue_create_host_buffer[DType.float32](
            batch * Int(model.input_width())
        )
        var output_host = context.enqueue_create_host_buffer[Self.dtype](
            out_count
        )
        var status_host = context.enqueue_create_host_buffer[DType.int32](1)
        var ce_exp = context.enqueue_create_buffer[DType.float32](out_count)
        var ce_row = context.enqueue_create_buffer[DType.float32](batch)
        context.synchronize()
        self.context = context^
        self.workspace = workspace^
        self.threads = threads
        self.input_host = input_host^
        self.output_host = output_host^
        self.status_host = status_host^
        self.ce_exponentials = ce_exp^
        self.ce_row_loss = ce_row^


def gpu_upload_f32_into[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    values: List[Float32],
    mut dst: DeviceBuffer[DType.float32],
) raises:
    if len(values) != len(dst) or len(values) != len(state.input_host):
        raise Error("max_gpu_backend:upload_extent_mismatch")
    for idx in range(len(values)):
        state.input_host[idx] = values[idx]
    state.context.enqueue_copy(dst_buf=dst, src_buf=state.input_host)


def gpu_download_output_and_status[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    mut output: DeviceBuffer[dtype],
    mut status: DeviceBuffer[DType.int32],
) raises -> Tuple[List[UInt64], Int32]:
    var count = len(output)
    if count != len(state.output_host):
        raise Error("max_gpu_backend:download_extent_mismatch")
    state.context.enqueue_copy(dst_buf=state.output_host, src_buf=output)
    state.context.enqueue_copy(dst_buf=state.status_host, src_buf=status)
    state.context.synchronize()
    var code = state.status_host[0]
    if code != 0:
        return (List[UInt64](), code)
    var bits = extract_storage_bits[dtype](
        state.output_host.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        count,
    )
    return (bits^, code)


def gpu_prepare_compute[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut src: DeviceBuffer[DType.float32],
    mut dst: DeviceBuffer[dtype],
    mut status: DeviceBuffer[DType.int32],
) raises:
    var count = len(src)
    if count != len(dst):
        raise Error("max_gpu_backend:prepare_extent_mismatch")
    if count <= 0:
        return
    comptime if dtype == DType.bfloat16:
        enqueue_max_gpu_round_fp32_to_bf16(
            state.context,
            src,
            rebind[DeviceBuffer[DType.bfloat16]](dst),
            count,
            state.threads,
        )
        enqueue_max_gpu_finite_scan[DType.bfloat16](
            state.context,
            rebind[DeviceBuffer[DType.bfloat16]](dst),
            count,
            status,
            STATUS_NON_FINITE,
        )
    else:
        state.context.enqueue_copy(
            dst_buf=rebind[DeviceBuffer[DType.float32]](dst), src_buf=src
        )
        enqueue_max_gpu_finite_scan[DType.float32](
            state.context,
            rebind[DeviceBuffer[DType.float32]](dst),
            count,
            status,
            STATUS_NON_FINITE,
        )


def gpu_project_forward[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    mut input: DeviceBuffer[dtype],
    mut weight: DeviceBuffer[dtype],
    mut output: DeviceBuffer[dtype],
    shape: ProjectionShape,
    mut status: DeviceBuffer[DType.int32],
) raises:
    _enqueue_projection_and_scan[dtype](
        state.context,
        state.workspace,
        input,
        weight,
        output,
        status,
        shape.batch,
        shape.input_width,
        shape.output_width,
        STATUS_NON_FINITE,
    )


def gpu_project_biased_forward[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    mut input: DeviceBuffer[dtype],
    mut weight: DeviceBuffer[dtype],
    mut bias: DeviceBuffer[dtype],
    mut output: DeviceBuffer[dtype],
    shape: ProjectionShape,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_biased_projection[dtype](
        state.context,
        state.workspace,
        input,
        weight,
        bias,
        output,
        shape.batch,
        shape.input_width,
        shape.output_width,
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context,
        output,
        shape.batch * shape.output_width,
        status,
        STATUS_NON_FINITE,
    )


def gpu_rms_norm_forward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut residual: DeviceBuffer[dtype],
    mut scale: DeviceBuffer[dtype],
    mut normalized: DeviceBuffer[dtype],
    mut mean_sq: DeviceBuffer[DType.float32],
    mut inv_rms: DeviceBuffer[DType.float32],
    dims: BatchWidth,
    eps: Float32,
    mut status: DeviceBuffer[DType.int32],
) raises:
    _enqueue_rms_norm_and_scans[dtype](
        state.context,
        residual,
        scale,
        normalized,
        mean_sq,
        inv_rms,
        status,
        dims.batch,
        dims.width,
        eps,
        state.threads,
        STATUS_NON_FINITE,
    )


def gpu_swiglu_forward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut up: DeviceBuffer[dtype],
    mut gate: DeviceBuffer[dtype],
    mut gated: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    _enqueue_swiglu_and_scan[dtype](
        state.context,
        up,
        gate,
        gated,
        status,
        count,
        state.threads,
        STATUS_NON_FINITE,
    )


def gpu_residual_forward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut residual: DeviceBuffer[dtype],
    mut delta: DeviceBuffer[dtype],
    mut next_residual: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    _enqueue_residual_and_scan[dtype](
        state.context,
        residual,
        delta,
        next_residual,
        status,
        count,
        state.threads,
        STATUS_NON_FINITE,
    )
