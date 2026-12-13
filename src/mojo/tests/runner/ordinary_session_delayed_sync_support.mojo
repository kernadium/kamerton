"""Delayed-synchronization test wrappers over ComputeBackend and ModelOptimizerOps."""

from std.collections import List
from std.ffi import external_call

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelOptimizerOps,
    ModelOptimizerStepOutput,
    ModelResetStepOutput,
)
from kamerton_mojo.engine.cpu_compute_backend import (
    CpuComputeBackend,
    HostBufferSlot,
)
from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ComputeBackend,
    ModelExecutionFailure,
    ProjectionShape,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import ModelParameters
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentNumericalUpdateRequest,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps


struct _SyncBarrier(Movable):
    """Pipe-backed rendezvous holding one completion wait until parent release."""

    var entered_fd: Int32
    var release_fd: Int32
    var hold_forward_sync: Bool
    var hold_next_status_sync: Bool

    def __init__(
        out self,
        *,
        entered_fd: Int32,
        release_fd: Int32,
        hold_forward_sync: Bool,
    ):
        self.entered_fd = entered_fd
        self.release_fd = release_fd
        self.hold_forward_sync = hold_forward_sync
        self.hold_next_status_sync = False

    def signal_and_wait(mut self) raises:
        var signal: List[UInt8] = [UInt8(83)]
        var wrote = external_call["kamerton_mojo_fs_write", Int64](
            self.entered_fd, signal.unsafe_ptr(), UInt64(1)
        )
        if wrote != 1:
            raise Error("delayed_sync_barrier_signal_failed")
        var reply: List[UInt8] = [UInt8(0)]
        var got = external_call["kamerton_mojo_fs_read", Int64](
            self.release_fd, reply.unsafe_ptr(), UInt64(1)
        )
        if got != 1 or reply[0] != UInt8(82):
            raise Error("delayed_sync_barrier_release_failed")


struct _DelayedSyncBackend(ComputeBackend):
    """ComputeBackend wrapper pausing at the exact completion sync seam."""

    comptime compute_dtype = DType.float32
    comptime F32 = HostBufferSlot[DType.float32]
    comptime Compute = HostBufferSlot[DType.float32]
    comptime I32 = HostBufferSlot[DType.int32]
    comptime U32 = HostBufferSlot[DType.uint32]

    var _inner: CpuComputeBackend[DType.float32]
    var _barrier: _SyncBarrier

    def __init__(
        out self,
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
        *,
        entered_fd: Int32,
        release_fd: Int32,
        hold_forward_sync: Bool,
    ):
        self._inner = CpuComputeBackend[DType.float32](model, workload)
        self._barrier = _SyncBarrier(
            entered_fd=entered_fd,
            release_fd=release_fd,
            hold_forward_sync=hold_forward_sync,
        )

    def alloc_f32(self, count: Int) raises -> Self.F32:
        return self._inner.alloc_f32(count)

    def alloc_compute(self, count: Int) raises -> Self.Compute:
        return self._inner.alloc_compute(count)

    def alloc_i32(self, count: Int) raises -> Self.I32:
        return self._inner.alloc_i32(count)

    def alloc_u32(self, count: Int) raises -> Self.U32:
        return self._inner.alloc_u32(count)

    def upload_f32(self, values: List[Float32]) raises -> Self.F32:
        return self._inner.upload_f32(values)

    def upload_u32(self, values: List[UInt32]) raises -> Self.U32:
        return self._inner.upload_u32(values)

    def upload_f32_into(
        mut self, values: List[Float32], mut dst: Self.F32
    ) raises:
        self._inner.upload_f32_into(values, dst)

    def upload_compute_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.Compute:
        return self._inner.upload_compute_bytes(payload, count)

    def upload_f32_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.F32:
        return self._inner.upload_f32_bytes(payload, count)

    def download_compute_bytes(
        self, mut buf: Self.Compute
    ) raises -> List[UInt8]:
        return self._inner.download_compute_bytes(buf)

    def download_f32_bytes(self, mut buf: Self.F32) raises -> List[UInt8]:
        return self._inner.download_f32_bytes(buf)

    def download_f32_bits(mut self, mut buf: Self.F32) raises -> List[UInt64]:
        return self._inner.download_f32_bits(buf)

    def download_compute_bits(
        mut self, mut buf: Self.Compute
    ) raises -> List[UInt64]:
        return self._inner.download_compute_bits(buf)

    def reset_status(mut self, mut status: Self.I32) raises:
        self._inner.reset_status(status)

    def prepare_compute_from_f32(
        mut self, mut src: Self.F32, mut dst: Self.Compute, mut status: Self.I32
    ) raises:
        self._inner.prepare_compute_from_f32(src, dst, status)

    def project(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut out: Self.Compute,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        self._inner.project(inp, wt, out, shape, st)

    def project_biased(
        mut self,
        mut inp: Self.Compute,
        mut wt: Self.Compute,
        mut bias: Self.Compute,
        mut out: Self.Compute,
        shape: ProjectionShape,
        mut st: Self.I32,
    ) raises:
        self._inner.project_biased(inp, wt, bias, out, shape, st)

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
        self._inner.rms_norm_forward(res, sc, norm, msq, irms, dims, eps, st)

    def swiglu_forward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.swiglu_forward(up, gate, out, count, st)

    def residual_forward(
        mut self,
        mut res: Self.Compute,
        mut delta: Self.Compute,
        mut out: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.residual_forward(res, delta, out, count, st)

    def mse_loss_forward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut loss: Self.F32,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.mse_loss_forward(pred, targ, loss, count, st)

    def cross_entropy_loss_forward(
        mut self,
        mut logits: Self.Compute,
        mut cls: Self.U32,
        mut prob: Self.F32,
        mut loss: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        self._inner.cross_entropy_loss_forward(
            logits, cls, prob, loss, dims, st
        )

    def mse_loss_backward(
        mut self,
        mut pred: Self.Compute,
        mut targ: Self.Compute,
        mut grad: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.mse_loss_backward(pred, targ, grad, count, st)

    def cross_entropy_loss_backward(
        mut self,
        mut prob: Self.F32,
        mut cls: Self.U32,
        mut grad: Self.Compute,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        self._inner.cross_entropy_loss_backward(prob, cls, grad, dims, st)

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
        self._inner.project_backward(inp, wt, dy, dx, dw, shape, st)

    def output_bias_backward(
        mut self,
        mut dy: Self.Compute,
        mut db: Self.F32,
        dims: BatchWidth,
        mut st: Self.I32,
    ) raises:
        self._inner.output_bias_backward(dy, db, dims, st)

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
        self._inner.rms_norm_backward(res, sc, dy, irms, dx, dsc, dims, st)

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
        self._inner.swiglu_backward(up, gate, dy, dup, dgate, count, st)

    def residual_backward(
        mut self,
        mut dy: Self.Compute,
        mut byp: Self.Compute,
        mut dwn: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.residual_backward(dy, byp, dwn, count, st)

    def add_gradients(
        mut self,
        mut left: Self.Compute,
        mut right: Self.Compute,
        mut res: Self.Compute,
        count: Int,
        mut st: Self.I32,
    ) raises:
        self._inner.add_gradients(left, right, res, count, st)

    def download_compute_bits_and_status(
        mut self, mut output: Self.Compute, mut status: Self.I32
    ) raises -> Tuple[List[UInt64], Int32]:
        if self._barrier.hold_forward_sync:
            self._barrier.signal_and_wait()
        return self._inner.download_compute_bits_and_status(output, status)

    def read_status(mut self, mut status: Self.I32) raises -> Int32:
        if self._barrier.hold_next_status_sync:
            self._barrier.hold_next_status_sync = False
            self._barrier.signal_and_wait()
        return self._inner.read_status(status)

    def completed_projection_count(self) -> UInt64:
        return self._inner.completed_projection_count()

    def storage_dtype_identifier(self) -> String:
        return self._inner.storage_dtype_identifier()


def _retag_gradients(
    gradients: List[ModelGradientBuffer[_DelayedSyncBackend]],
) -> List[ModelGradientBuffer[CpuComputeBackend[DType.float32]]]:
    var converted = List[ModelGradientBuffer[CpuComputeBackend[DType.float32]]](
        capacity=len(gradients)
    )
    for idx in range(len(gradients)):
        converted.append(
            ModelGradientBuffer[CpuComputeBackend[DType.float32]](
                gradients[idx].canonical_name,
                gradients[idx].dimensions,
                HostBufferSlot[DType.float32](
                    gradients[idx].values.data.copy()
                ),
            )
        )
    return converted^


comptime _DelayedOptBuffers = ModelOptimizerBuffers[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]
comptime _DelayedStepOut = ModelOptimizerStepOutput[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
    HostBufferSlot[DType.uint64],
]
comptime _DelayedResetOut = ModelResetStepOutput[
    HostBufferSlot[DType.float32],
    HostBufferSlot[DType.uint8],
]


struct _DelayedSyncOptimizerOps(ModelOptimizerOps):
    """ModelOptimizerOps wrapper arming the final adopt_updated_masters sync."""

    comptime Backend = _DelayedSyncBackend
    comptime U8 = HostBufferSlot[DType.uint8]
    comptime U64 = HostBufferSlot[DType.uint64]

    var _inner: CpuOptimizerOps[DType.float32]

    def __init__(out self):
        self._inner = CpuOptimizerOps[DType.float32]()

    def upload_u8(
        mut self, mut backend: Self.Backend, values: List[UInt8]
    ) raises -> Self.U8:
        return self._inner.upload_u8(backend._inner, values)

    def upload_u64(
        mut self, mut backend: Self.Backend, values: List[UInt64]
    ) raises -> Self.U64:
        return self._inner.upload_u64(backend._inner, values)

    def upload_f32_words(
        mut self, mut backend: Self.Backend, words: List[UInt32]
    ) raises -> Self.Backend.F32:
        return self._inner.upload_f32_words(backend._inner, words)

    def download_u8(
        mut self, mut backend: Self.Backend, mut buf: Self.U8
    ) raises -> List[UInt8]:
        return self._inner.download_u8(backend._inner, buf)

    def download_u64(
        mut self, mut backend: Self.Backend, mut buf: Self.U64
    ) raises -> List[UInt64]:
        return self._inner.download_u64(backend._inner, buf)

    def download_f32_words(
        mut self, mut backend: Self.Backend, mut buf: Self.Backend.F32
    ) raises -> List[UInt32]:
        return self._inner.download_f32_words(backend._inner, buf)

    def compute_parameter_fingerprint(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut template: Self.U8,
        offsets: List[Int],
    ) raises -> String:
        return self._inner.compute_parameter_fingerprint(
            backend._inner, masters, template, offsets
        )

    def compute_gradient_digest(
        mut self,
        mut backend: Self.Backend,
        mut gradients: List[ModelGradientBuffer[Self.Backend]],
        mut buffers: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
    ) raises -> String:
        var converted = _retag_gradients(gradients)
        return self._inner.compute_gradient_digest(
            backend._inner, converted, buffers
        )

    def apply_update(
        mut self,
        mut backend: _DelayedSyncBackend,
        mut masters: ModelParameters[HostBufferSlot[DType.float32]],
        mut gradients: List[ModelGradientBuffer[_DelayedSyncBackend]],
        mut current: _DelayedOptBuffers,
        request: _ResidentNumericalUpdateRequest,
        mut status: HostBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _DelayedStepOut:
        var converted = _retag_gradients(gradients)
        var step_out = self._inner.apply_update(
            backend._inner,
            masters,
            converted,
            current,
            request,
            status,
        )
        backend._barrier.hold_next_status_sync = True
        return step_out^

    def apply_reset(
        mut self,
        mut backend: _DelayedSyncBackend,
        mut masters: ModelParameters[HostBufferSlot[DType.float32]],
        mut current: _DelayedOptBuffers,
        mut fingerprint_template: HostBufferSlot[DType.uint8],
        fingerprint_offsets: List[Int],
        request: _ResidentNumericalResetRequest,
        mut status: HostBufferSlot[DType.int32],
    ) raises ModelExecutionFailure -> _DelayedResetOut:
        return self._inner.apply_reset(
            backend._inner,
            masters,
            current,
            fingerprint_template,
            fingerprint_offsets,
            request,
            status,
        )
