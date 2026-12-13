"""MAX GPU ComputeBackend adapter over DeviceBuffer and single-source kernels."""

from std.collections import List
from max.gpu.host import DeviceBuffer

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ComputeBackend,
    DeviceBufferSlot,
    ProjectionShape,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import (
    gpu_add_gradients,
    gpu_cross_entropy_loss_backward,
    gpu_cross_entropy_loss_forward,
    gpu_download_bits,
    gpu_download_bytes,
    gpu_mse_loss_backward,
    gpu_mse_loss_forward,
    gpu_output_bias_backward,
    gpu_project_backward,
    gpu_residual_backward,
    gpu_rms_norm_backward,
    gpu_swiglu_backward,
    gpu_upload_bytes,
    gpu_upload_scalars,
)
from kamerton_mojo.engine.max_gpu.max_gpu_forward_ops import (
    _GpuBackendState,
    gpu_download_output_and_status,
    gpu_prepare_compute,
    gpu_project_biased_forward,
    gpu_project_forward,
    gpu_residual_forward,
    gpu_rms_norm_forward,
    gpu_swiglu_forward,
    gpu_upload_f32_into,
)


struct GpuBufferSlot[dtype: DType](DeviceBufferSlot):
    """Device-resident MAX GPU buffer implementing DeviceBufferSlot."""

    var buf: DeviceBuffer[Self.dtype]

    def __init__(out self, var buf: DeviceBuffer[Self.dtype]):
        self.buf = buf^

    def length(self) -> Int:
        return len(self.buf)


struct MaxGpuComputeBackend[dtype: DType](ComputeBackend):
    """MAX GPU backend owning DeviceContext, matrix workspace, and pinned host IO."""

    comptime compute_dtype = Self.dtype
    comptime F32 = GpuBufferSlot[DType.float32]
    comptime Compute = GpuBufferSlot[Self.dtype]
    comptime I32 = GpuBufferSlot[DType.int32]
    comptime U32 = GpuBufferSlot[DType.uint32]

    var _state: _GpuBackendState[Self.dtype]

    def __init__(
        out self,
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
        device_ordinal: Int,
        device_api: String,
    ) raises:
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.bfloat16
        )
        self._state = _GpuBackendState[Self.dtype](
            model, workload, device_ordinal, device_api
        )

    def alloc_f32(self, count: Int) raises -> Self.F32:
        return Self.F32(
            self._state.context.enqueue_create_buffer[DType.float32](count)
        )

    def alloc_compute(self, count: Int) raises -> Self.Compute:
        return Self.Compute(
            self._state.context.enqueue_create_buffer[Self.dtype](count)
        )

    def alloc_i32(self, count: Int) raises -> Self.I32:
        return Self.I32(
            self._state.context.enqueue_create_buffer[DType.int32](count)
        )

    def alloc_u32(self, count: Int) raises -> Self.U32:
        return Self.U32(
            self._state.context.enqueue_create_buffer[DType.uint32](count)
        )

    def upload_f32(self, values: List[Float32]) raises -> Self.F32:
        return Self.F32(
            gpu_upload_scalars[DType.float32](self._state.context, values)
        )

    def upload_u32(self, values: List[UInt32]) raises -> Self.U32:
        return Self.U32(
            gpu_upload_scalars[DType.uint32](self._state.context, values)
        )

    def upload_f32_into(
        mut self, values: List[Float32], mut dst: Self.F32
    ) raises:
        gpu_upload_f32_into(self._state, values, dst.buf)

    def upload_compute_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.Compute:
        return Self.Compute(
            gpu_upload_bytes[Self.dtype](self._state.context, payload, count)
        )

    def upload_f32_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.F32:
        return Self.F32(
            gpu_upload_bytes[DType.float32](self._state.context, payload, count)
        )

    def download_compute_bytes(
        self, mut buf: Self.Compute
    ) raises -> List[UInt8]:
        return gpu_download_bytes[Self.dtype](self._state.context, buf.buf)

    def download_f32_bytes(self, mut buf: Self.F32) raises -> List[UInt8]:
        return gpu_download_bytes[DType.float32](self._state.context, buf.buf)

    def download_f32_bits(mut self, mut buf: Self.F32) raises -> List[UInt64]:
        return gpu_download_bits[DType.float32](self._state.context, buf.buf)

    def download_compute_bits(
        mut self, mut buf: Self.Compute
    ) raises -> List[UInt64]:
        return gpu_download_bits[Self.dtype](self._state.context, buf.buf)

    def reset_status(mut self, mut st: Self.I32) raises:
        self._state.status_host[0] = Int32(0)
        self._state.context.enqueue_copy(
            dst_buf=st.buf, src_buf=self._state.status_host
        )

    def prepare_compute_from_f32(
        mut self, mut src: Self.F32, mut dst: Self.Compute, mut st: Self.I32
    ) raises:
        gpu_prepare_compute(self._state, src.buf, dst.buf, st.buf)

    def project(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut out: Self.Compute,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        gpu_project_forward(
            self._state, inp.buf, wt.buf, out.buf, shape, st.buf
        )

    def project_biased(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut bias: Self.Compute,
        mut out: Self.Compute,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        gpu_project_biased_forward(
            self._state, inp.buf, wt.buf, bias.buf, out.buf, shape, st.buf
        )

    def rms_norm_forward(
        mut self,
        mut res: Self.Compute,
        mut sc: Self.Compute,
        mut norm: Self.Compute,
        mut msq: Self.F32,
        mut irms: Self.F32,
        dims: BatchWidth,
        eps: Float32,
        mut st: Self.I32,
    ) raises:
        gpu_rms_norm_forward(
            self._state,
            res.buf,
            sc.buf,
            norm.buf,
            msq.buf,
            irms.buf,
            dims,
            eps,
            st.buf,
        )

    def swiglu_forward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_swiglu_forward(
            self._state, up.buf, gate.buf, out.buf, count, st.buf
        )

    def residual_forward(
        mut self,
        mut res: Self.Compute,
        mut delta: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_residual_forward(
            self._state, res.buf, delta.buf, out.buf, count, st.buf
        )

    def mse_loss_forward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut loss: Self.F32,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_mse_loss_forward(
            self._state, pred.buf, targ.buf, loss.buf, count, st.buf
        )

    def cross_entropy_loss_forward(
        mut self,
        mut logits: Self.Compute,
        mut cls: Self.U32,
        mut prob: Self.F32,
        mut loss: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        gpu_cross_entropy_loss_forward(
            self._state, logits.buf, cls.buf, prob.buf, loss.buf, dims, st.buf
        )

    def mse_loss_backward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut grad: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_mse_loss_backward(
            self._state, pred.buf, targ.buf, grad.buf, count, st.buf
        )

    def cross_entropy_loss_backward(
        mut self,
        mut prob: Self.F32,
        mut cls: Self.U32,
        mut grad: Self.Compute,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        gpu_cross_entropy_loss_backward(
            self._state, prob.buf, cls.buf, grad.buf, dims, st.buf
        )

    def project_backward(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut dy: Self.Compute,
        mut dx: Self.Compute,
        mut dw: Self.F32,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        gpu_project_backward(
            self._state, inp.buf, wt.buf, dy.buf, dx.buf, dw.buf, shape, st.buf
        )

    def output_bias_backward(
        mut self,
        mut dy: Self.Compute,
        mut db: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        gpu_output_bias_backward(self._state, dy.buf, db.buf, dims, st.buf)

    def rms_norm_backward(
        mut self,
        mut res: Self.Compute,
        mut sc: Self.Compute,
        mut dy: Self.Compute,
        mut irms: Self.F32,
        mut dx: Self.Compute,
        mut dsc: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        gpu_rms_norm_backward(
            self._state,
            res.buf,
            sc.buf,
            dy.buf,
            irms.buf,
            dx.buf,
            dsc.buf,
            dims,
            st.buf,
        )

    def swiglu_backward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut dy: Self.Compute,
        mut dup: Self.Compute,
        mut dgate: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_swiglu_backward(
            self._state,
            up.buf,
            gate.buf,
            dy.buf,
            dup.buf,
            dgate.buf,
            count,
            st.buf,
        )

    def residual_backward(
        mut self,
        mut dy: Self.Compute,
        mut byp: Self.Compute,
        mut dwn: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_residual_backward(
            self._state, dy.buf, byp.buf, dwn.buf, count, st.buf
        )

    def add_gradients(
        mut self,
        mut left: Self.Compute,
        mut right: Self.Compute,
        mut res: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        gpu_add_gradients(
            self._state, left.buf, right.buf, res.buf, count, st.buf
        )

    def download_compute_bits_and_status(
        mut self, mut output: Self.Compute, mut status: Self.I32
    ) raises -> Tuple[List[UInt64], Int32]:
        return gpu_download_output_and_status(
            self._state, output.buf, status.buf
        )

    def read_status(mut self, mut status: Self.I32) raises -> Int32:
        self._state.context.enqueue_copy(
            dst_buf=self._state.status_host, src_buf=status.buf
        )
        self._state.context.synchronize()
        return self._state.status_host[0]

    def completed_projection_count(self) -> UInt64:
        return self._state.workspace.enqueued_projection_count

    def storage_dtype_identifier(self) -> String:
        comptime if Self.dtype == DType.bfloat16:
            return "bf16"
        return "fp32"


def max_gpu_device_identity[
    dtype: DType
](backend: MaxGpuComputeBackend[dtype]) raises -> Tuple[String, String, Int64]:
    return (
        backend._state.context.api(),
        backend._state.context.name(),
        backend._state.context.id(),
    )
