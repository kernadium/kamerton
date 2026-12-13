"""Multi-core CPU forward kernel helpers and workspace for CpuComputeBackend."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.cpu_backend_ops import (
    cpu_transpose_matrix,
    record_cpu_flags,
    scan_cpu_finite,
)
from kamerton_mojo.engine.device_backend import BatchWidth, ProjectionShape
from kamerton_mojo.kernels.core.cpu_dispatch import (
    dispatch_cpu_ranges,
    dispatch_cpu_work,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    residual_forward_element,
    rms_norm_forward_row,
    round_fp32_to_storage,
    swiglu_forward_element,
)
from kamerton_mojo.kernels.native_cpu_matrix_storage import (
    execute_cpu_projection_into,
)


struct _CpuWorkspace[dtype: DType](Movable):
    """Reusable scratch buffers and projection counter for CpuComputeBackend."""

    var scratch: List[Float32]
    var transposed: List[Scalar[Self.dtype]]
    var absent_bias: List[Scalar[Self.dtype]]
    var projection_count: UInt64

    def __init__(
        out self, model: ModelConfiguration, workload: WorkloadConfiguration
    ):
        var widest = max(
            max(Int(model.input_width()), Int(model.model_width())),
            max(Int(model.intermediate_width()), Int(model.output_width())),
        )
        var extent = max(Int(workload.batch_size()), widest) * widest
        self.scratch = List[Float32](length=extent, fill=Float32(0))
        self.transposed = List[Scalar[Self.dtype]](
            length=extent, fill=Scalar[Self.dtype](0)
        )
        self.absent_bias = List[Scalar[Self.dtype]](
            length=1, fill=Scalar[Self.dtype](0)
        )
        self.projection_count = 0


def cpu_prepare_compute[
    dtype: DType
](
    mut src: List[Float32],
    mut dst: List[Scalar[dtype]],
    mut status: List[Int32],
) raises:
    var count = len(src)
    if count != len(dst):
        raise Error("cpu_backend:prepare_extent_mismatch")
    if count <= 0:
        return
    var src_p = src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dst_p = dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def convert_worker(task: Int, start: Int, end: Int) {imm src_p, imm dst_p}:
        _ = task
        for idx in range(start, end):
            dst_p.unsafe_offset(idx)[] = round_fp32_to_storage[dtype](
                src_p.unsafe_offset(idx)[]
            )

    _ = dispatch_cpu_ranges(convert_worker, count)
    scan_cpu_finite[dtype](dst, count, status)


def cpu_project_unbiased[
    dtype: DType
](
    mut work: _CpuWorkspace[dtype],
    input: List[Scalar[dtype]],
    weight: List[Scalar[dtype]],
    mut output: List[Scalar[dtype]],
    shape: ProjectionShape,
    mut status: List[Int32],
) raises:
    try:
        execute_cpu_projection_into[dtype, dtype, True, False](
            input,
            weight,
            work.absent_bias,
            output,
            work.scratch,
            shape.batch,
            shape.input_width,
            shape.output_width,
        )
    except error:
        raise Error(error.identifier())
    work.projection_count += 1
    scan_cpu_finite[dtype](output, shape.batch * shape.output_width, status)


def cpu_project_biased[
    dtype: DType
](
    mut work: _CpuWorkspace[dtype],
    input: List[Scalar[dtype]],
    weight: List[Scalar[dtype]],
    bias: List[Scalar[dtype]],
    mut output: List[Scalar[dtype]],
    shape: ProjectionShape,
    mut status: List[Int32],
) raises:
    try:
        execute_cpu_projection_into[dtype, dtype, True, True](
            input,
            weight,
            bias,
            output,
            work.scratch,
            shape.batch,
            shape.input_width,
            shape.output_width,
        )
    except error:
        raise Error(error.identifier())
    work.projection_count += 1
    scan_cpu_finite[dtype](output, shape.batch * shape.output_width, status)


def cpu_project_backward[
    dtype: DType
](
    mut work: _CpuWorkspace[dtype],
    mut input: List[Scalar[dtype]],
    mut weight: List[Scalar[dtype]],
    mut out_grad: List[Scalar[dtype]],
    mut input_grad: List[Scalar[dtype]],
    mut weight_grad: List[Float32],
    shape: ProjectionShape,
    mut status: List[Int32],
) raises:
    try:
        execute_cpu_projection_into[dtype, dtype, False, False](
            out_grad,
            weight,
            work.absent_bias,
            input_grad,
            work.scratch,
            shape.batch,
            shape.output_width,
            shape.input_width,
        )
        cpu_transpose_matrix[dtype](
            out_grad, work.transposed, shape.batch, shape.output_width
        )
        execute_cpu_projection_into[dtype, DType.float32, False, False](
            work.transposed,
            input,
            work.absent_bias,
            weight_grad,
            work.scratch,
            shape.output_width,
            shape.batch,
            shape.input_width,
        )
    except error:
        raise Error(error.identifier())
    work.projection_count += 2
    scan_cpu_finite[dtype](input_grad, shape.batch * shape.input_width, status)
    scan_cpu_finite[DType.float32](
        weight_grad, shape.output_width * shape.input_width, status
    )


def cpu_rms_norm_forward[
    dtype: DType
](
    mut residual: List[Scalar[dtype]],
    mut scale: List[Scalar[dtype]],
    mut normalized: List[Scalar[dtype]],
    mut mean_sq: List[Float32],
    mut inv_rms: List[Float32],
    dims: BatchWidth,
    eps: Float32,
    mut status: List[Int32],
):
    if dims.batch <= 0:
        return
    var row_errors = List[UInt8](length=dims.batch, fill=UInt8(0))
    var res_p = residual.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sc_p = scale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var out_p = normalized.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ms_p = mean_sq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ir_p = inv_rms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var er_p = row_errors.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var width = dims.width

    def worker(
        row: Int,
    ) {
        imm res_p,
        imm sc_p,
        imm out_p,
        imm ms_p,
        imm ir_p,
        imm er_p,
        imm width,
        imm eps,
    }:
        if not rms_norm_forward_row[dtype](
            row, res_p, sc_p, out_p, ms_p, ir_p, width, eps
        ):
            er_p.unsafe_offset(row)[] = UInt8(1)

    dispatch_cpu_work(worker, dims.batch)
    record_cpu_flags(row_errors, status)
    scan_cpu_finite[dtype](normalized, dims.batch * dims.width, status)


def cpu_swiglu_forward[
    dtype: DType
](
    mut up: List[Scalar[dtype]],
    mut gate: List[Scalar[dtype]],
    mut gated: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var up_p = up.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var gt_p = gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var out_p = gated.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(task: Int, start: Int, end: Int) {imm up_p, imm gt_p, imm out_p}:
        _ = task
        for idx in range(start, end):
            swiglu_forward_element[dtype](idx, up_p, gt_p, out_p)

    _ = dispatch_cpu_ranges(worker, count)
    scan_cpu_finite[dtype](gated, count, status)


def cpu_residual_forward[
    dtype: DType
](
    mut residual: List[Scalar[dtype]],
    mut delta: List[Scalar[dtype]],
    mut next_residual: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var res_p = residual.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var del_p = delta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var out_p = next_residual.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm res_p, imm del_p, imm out_p}:
        _ = task
        for idx in range(start, end):
            residual_forward_element[dtype](idx, res_p, del_p, out_p)

    _ = dispatch_cpu_ranges(worker, count)
    scan_cpu_finite[dtype](next_residual, count, status)
