"""Multi-core CPU ComputeBackend over host buffers and single-source kernels."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.cpu_backend_ops import (
    cpu_add_gradients,
    cpu_cross_entropy_loss_backward,
    cpu_cross_entropy_loss_forward,
    cpu_mse_loss_backward,
    cpu_mse_loss_forward,
    cpu_output_bias_backward,
    cpu_residual_backward,
    cpu_rms_norm_backward,
    cpu_swiglu_backward,
)
from kamerton_mojo.engine.cpu_forward_ops import (
    _CpuWorkspace,
    cpu_prepare_compute,
    cpu_project_backward,
    cpu_project_biased,
    cpu_project_unbiased,
    cpu_residual_forward,
    cpu_rms_norm_forward,
    cpu_swiglu_forward,
)
from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ComputeBackend,
    DeviceBufferSlot,
    ProjectionShape,
)
from kamerton_mojo.engine.storage_bytes import (
    extract_storage_bits,
    pack_storage_bytes,
    unpack_storage_bytes,
    validate_storage_payload,
)
from kamerton_mojo.kernels.core.cpu_dispatch import unpack_cpu_buffer


struct HostBufferSlot[dtype: DType](DeviceBufferSlot):
    """Contiguous host RAM buffer implementing DeviceBufferSlot."""

    var data: List[Scalar[Self.dtype]]

    def __init__(out self, count: Int):
        self.data = List[Scalar[Self.dtype]](
            length=count, fill=Scalar[Self.dtype](0)
        )

    def __init__(out self, var values: List[Scalar[Self.dtype]]):
        self.data = values^

    def length(self) -> Int:
        return len(self.data)


def _host_decode[
    dtype: DType
](payload: List[UInt8], count: Int) raises -> HostBufferSlot[dtype]:
    validate_storage_payload[dtype](payload, count)
    var dst = HostBufferSlot[dtype](count)
    unpack_storage_bytes[dtype](
        payload,
        count,
        dst.data.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
    )
    return dst^


def _host_encode[dtype: DType](mut buf: HostBufferSlot[dtype]) -> List[UInt8]:
    return pack_storage_bytes[dtype](
        buf.data.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        len(buf.data),
    )


def _host_bits[
    dtype: DType
](mut buf: HostBufferSlot[dtype]) raises -> List[UInt64]:
    return extract_storage_bits[dtype](
        buf.data.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        len(buf.data),
    )


struct CpuComputeBackend[dtype: DType](ComputeBackend):
    """Physical-core CPU backend sharing kernels/core and native_projection."""

    comptime compute_dtype = Self.dtype
    comptime F32 = HostBufferSlot[DType.float32]
    comptime Compute = HostBufferSlot[Self.dtype]
    comptime I32 = HostBufferSlot[DType.int32]
    comptime U32 = HostBufferSlot[DType.uint32]

    var _work: _CpuWorkspace[Self.dtype]

    def __init__(
        out self, model: ModelConfiguration, workload: WorkloadConfiguration
    ):
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.bfloat16
        )
        self._work = _CpuWorkspace[Self.dtype](model, workload)

    def alloc_f32(self, count: Int) raises -> Self.F32:
        return Self.F32(count)

    def alloc_compute(self, count: Int) raises -> Self.Compute:
        return Self.Compute(count)

    def alloc_i32(self, count: Int) raises -> Self.I32:
        return Self.I32(count)

    def alloc_u32(self, count: Int) raises -> Self.U32:
        return Self.U32(count)

    def upload_f32(self, values: List[Float32]) raises -> Self.F32:
        return Self.F32(values.copy())

    def upload_u32(self, values: List[UInt32]) raises -> Self.U32:
        return Self.U32(values.copy())

    def upload_f32_into(
        mut self, values: List[Float32], mut dst: Self.F32
    ) raises:
        if len(values) != len(dst.data):
            raise Error("cpu_backend:upload_extent_mismatch")
        for idx in range(len(values)):
            dst.data[idx] = values[idx]

    def upload_compute_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.Compute:
        return _host_decode[Self.dtype](payload, count)

    def upload_f32_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.F32:
        return _host_decode[DType.float32](payload, count)

    def download_compute_bytes(
        self, mut buf: Self.Compute
    ) raises -> List[UInt8]:
        return _host_encode[Self.dtype](buf)

    def download_f32_bytes(self, mut buf: Self.F32) raises -> List[UInt8]:
        return _host_encode[DType.float32](buf)

    def download_f32_bits(mut self, mut buf: Self.F32) raises -> List[UInt64]:
        return _host_bits[DType.float32](buf)

    def download_compute_bits(
        mut self, mut buf: Self.Compute
    ) raises -> List[UInt64]:
        return _host_bits[Self.dtype](buf)

    def reset_status(mut self, mut status: Self.I32) raises:
        status.data[0] = Int32(0)

    def prepare_compute_from_f32(
        mut self, mut src: Self.F32, mut dst: Self.Compute, mut status: Self.I32
    ) raises:
        cpu_prepare_compute[Self.dtype](src.data, dst.data, status.data)

    def project(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut out: Self.Compute,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        cpu_project_unbiased[Self.dtype](
            self._work, inp.data, wt.data, out.data, shape, st.data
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
        cpu_project_biased[Self.dtype](
            self._work, inp.data, wt.data, bias.data, out.data, shape, st.data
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
        cpu_rms_norm_forward[Self.dtype](
            res.data,
            sc.data,
            norm.data,
            msq.data,
            irms.data,
            dims,
            eps,
            st.data,
        )

    def swiglu_forward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_swiglu_forward[Self.dtype](
            up.data, gate.data, out.data, count, st.data
        )

    def residual_forward(
        mut self,
        mut res: Self.Compute,
        mut delta: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_residual_forward[Self.dtype](
            res.data, delta.data, out.data, count, st.data
        )

    def mse_loss_forward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut loss: Self.F32,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_mse_loss_forward[Self.dtype](
            pred.data, targ.data, loss.data, count, st.data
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
        cpu_cross_entropy_loss_forward[Self.dtype](
            logits.data,
            cls.data,
            prob.data,
            loss.data,
            dims.batch,
            dims.width,
            st.data,
        )

    def mse_loss_backward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut grad: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_mse_loss_backward[Self.dtype](
            pred.data, targ.data, grad.data, count, st.data
        )

    def cross_entropy_loss_backward(
        mut self,
        mut prob: Self.F32,
        mut cls: Self.U32,
        mut grad: Self.Compute,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        cpu_cross_entropy_loss_backward[Self.dtype](
            prob.data, cls.data, grad.data, dims.batch, dims.width, st.data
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
        cpu_project_backward[Self.dtype](
            self._work,
            inp.data,
            wt.data,
            dy.data,
            dx.data,
            dw.data,
            shape,
            st.data,
        )

    def output_bias_backward(
        mut self,
        mut dy: Self.Compute,
        mut db: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        cpu_output_bias_backward[Self.dtype](
            dy.data, db.data, dims.batch, dims.width, st.data
        )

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
        cpu_rms_norm_backward[Self.dtype](
            res.data,
            sc.data,
            dy.data,
            irms.data,
            dx.data,
            dsc.data,
            dims.batch,
            dims.width,
            st.data,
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
        cpu_swiglu_backward[Self.dtype](
            up.data, gate.data, dy.data, dup.data, dgate.data, count, st.data
        )

    def residual_backward(
        mut self,
        mut dy: Self.Compute,
        mut byp: Self.Compute,
        mut dwn: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_residual_backward[Self.dtype](
            dy.data, byp.data, dwn.data, count, st.data
        )

    def add_gradients(
        mut self,
        mut left: Self.Compute,
        mut right: Self.Compute,
        mut res: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        cpu_add_gradients[Self.dtype](
            left.data, right.data, res.data, count, st.data
        )

    def download_compute_bits_and_status(
        mut self, mut output: Self.Compute, mut status: Self.I32
    ) raises -> Tuple[List[UInt64], Int32]:
        var code = status.data[0]
        if code != 0:
            return (List[UInt64](), code)
        try:
            return (unpack_cpu_buffer[Self.dtype](output.data), code)
        except error:
            raise Error(error.identifier())

    def read_status(mut self, mut status: Self.I32) raises -> Int32:
        return status.data[0]

    def completed_projection_count(self) -> UInt64:
        return self._work.projection_count

    def storage_dtype_identifier(self) -> String:
        comptime if Self.dtype == DType.bfloat16:
            return "bf16"
        return "fp32"
