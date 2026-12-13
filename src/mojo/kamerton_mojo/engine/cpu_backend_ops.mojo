"""Multi-core CPU loss and backward kernel helpers for CpuComputeBackend."""

from std.collections import List
from std.math import isfinite

from kamerton_mojo.engine.device_backend import (
    STATUS_CLASS_INDEX_OUT_OF_RANGE,
    STATUS_NON_FINITE,
)
from kamerton_mojo.kernels.core.backward_kernels import (
    add_gradients_element,
    output_bias_gradient_feature,
    residual_backward_element,
    rms_norm_input_gradient_row,
    rms_norm_scale_gradient_feature,
    swiglu_backward_element,
)
from kamerton_mojo.kernels.core.cpu_dispatch import (
    cpu_physical_workers,
    dispatch_cpu_ranges,
    dispatch_cpu_work,
)
from kamerton_mojo.kernels.core.forward_kernels import load_storage_fp32
from kamerton_mojo.kernels.core.loss_kernels import (
    mean_row_loss_fp32_reduce,
    mean_squared_error_backward_element,
    mean_squared_error_forward_reduce,
    softmax_cross_entropy_backward_element,
    softmax_cross_entropy_forward_row,
)


def record_cpu_flags(flags: List[UInt8], mut status: List[Int32]):
    for flag in flags:
        if flag != 0:
            if status[0] == 0:
                status[0] = STATUS_NON_FINITE
            return


def scan_cpu_finite[
    dtype: DType
](mut values: List[Scalar[dtype]], count: Int, mut status: List[Int32]):
    if status[0] != 0 or count <= 0:
        return
    var workers = cpu_physical_workers(count)
    var flags = List[UInt8](length=workers, fill=UInt8(0))
    var ptr = values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_p = flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(task: Int, start: Int, end: Int) {imm ptr, imm err_p}:
        for idx in range(start, end):
            if not isfinite(load_storage_fp32[dtype](ptr.unsafe_offset(idx)[])):
                err_p.unsafe_offset(task)[] = UInt8(1)
                return

    _ = dispatch_cpu_ranges(worker, count)
    record_cpu_flags(flags, status)


def cpu_transpose_matrix[
    dtype: DType
](
    mut src: List[Scalar[dtype]],
    mut dst: List[Scalar[dtype]],
    rows: Int,
    cols: Int,
):
    var total = rows * cols
    if len(dst) < total:
        dst.resize(total, Scalar[dtype](0))
    if total <= 0:
        return
    var src_p = src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dst_p = dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(row: Int) {imm src_p, imm dst_p, imm rows, imm cols}:
        var row_offset = row * cols
        for col in range(cols):
            dst_p.unsafe_offset(col * rows + row)[] = src_p.unsafe_offset(
                row_offset + col
            )[]

    dispatch_cpu_work(worker, rows)


def cpu_mse_loss_forward[
    dtype: DType
](
    mut prediction: List[Scalar[dtype]],
    mut target: List[Scalar[dtype]],
    mut loss: List[Float32],
    count: Int,
    mut status: List[Int32],
):
    if status[0] != 0:
        return
    var pred_p = prediction.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var targ_p = target.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var reduced = mean_squared_error_forward_reduce[dtype](
        pred_p, targ_p, count
    )
    loss[0] = reduced[0]
    if not reduced[1]:
        status[0] = STATUS_NON_FINITE


def cpu_cross_entropy_loss_forward[
    dtype: DType
](
    mut logits: List[Scalar[dtype]],
    mut classes: List[UInt32],
    mut softmax_prob: List[Float32],
    mut loss: List[Float32],
    batch: Int,
    width: Int,
    mut status: List[Int32],
):
    if status[0] != 0:
        return
    for row in range(batch):
        if classes[row] >= UInt32(width):
            status[0] = STATUS_CLASS_INDEX_OUT_OF_RANGE
            return
    var exponentials = List[Float32](length=batch * width, fill=Float32(0))
    var row_loss = List[Float32](length=batch, fill=Float32(0))
    var row_errors = List[UInt8](length=batch, fill=UInt8(0))
    var log_p = logits.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cls_p = classes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var exp_p = exponentials.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var prob_p = softmax_prob.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rloss_p = row_loss.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_p = row_errors.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def row_worker(
        row: Int,
    ) {
        imm log_p,
        imm cls_p,
        imm exp_p,
        imm prob_p,
        imm rloss_p,
        imm err_p,
        imm width,
    }:
        if not softmax_cross_entropy_forward_row[dtype, DType.float32](
            row, log_p, cls_p, exp_p, prob_p, rloss_p, width
        ):
            err_p.unsafe_offset(row)[] = UInt8(1)

    dispatch_cpu_work(row_worker, batch)
    record_cpu_flags(row_errors, status)
    if status[0] != 0:
        return
    var reduced = mean_row_loss_fp32_reduce(rloss_p, batch)
    loss[0] = reduced[0]
    if not reduced[1]:
        status[0] = STATUS_NON_FINITE


def cpu_mse_loss_backward[
    dtype: DType
](
    mut prediction: List[Scalar[dtype]],
    mut target: List[Scalar[dtype]],
    mut pred_grad: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var workers = cpu_physical_workers(count)
    var flags = List[UInt8](length=workers, fill=UInt8(0))
    var pred_p = prediction.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var targ_p = target.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var grad_p = pred_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_p = flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm pred_p, imm targ_p, imm grad_p, imm err_p, imm count}:
        for idx in range(start, end):
            if not mean_squared_error_backward_element[dtype](
                idx, pred_p, targ_p, grad_p, count, Float32(1)
            ):
                err_p.unsafe_offset(task)[] = UInt8(1)

    _ = dispatch_cpu_ranges(worker, count)
    record_cpu_flags(flags, status)
    scan_cpu_finite[dtype](pred_grad, count, status)


def cpu_cross_entropy_loss_backward[
    dtype: DType
](
    mut softmax_prob: List[Float32],
    mut classes: List[UInt32],
    mut logits_grad: List[Scalar[dtype]],
    batch: Int,
    width: Int,
    mut status: List[Int32],
):
    var count = batch * width
    if count <= 0:
        return
    var workers = cpu_physical_workers(count)
    var flags = List[UInt8](length=workers, fill=UInt8(0))
    var prob_p = softmax_prob.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cls_p = classes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var grad_p = logits_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_p = flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm prob_p, imm cls_p, imm grad_p, imm err_p, imm batch, imm width}:
        for idx in range(start, end):
            if not softmax_cross_entropy_backward_element[DType.float32, dtype](
                idx, prob_p, cls_p, grad_p, batch, width, Float32(1)
            ):
                err_p.unsafe_offset(task)[] = UInt8(1)

    _ = dispatch_cpu_ranges(worker, count)
    record_cpu_flags(flags, status)
    scan_cpu_finite[dtype](logits_grad, count, status)


def cpu_output_bias_backward[
    dtype: DType
](
    mut out_grad: List[Scalar[dtype]],
    mut bias_grad: List[Float32],
    batch: Int,
    width: Int,
    mut status: List[Int32],
):
    if width <= 0:
        return
    var grad_p = out_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bias_p = bias_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(feature: Int) {imm grad_p, imm bias_p, imm batch, imm width}:
        output_bias_gradient_feature[dtype](
            feature, grad_p, bias_p, batch, width
        )

    dispatch_cpu_work(worker, width)
    scan_cpu_finite[DType.float32](bias_grad, width, status)


def cpu_rms_norm_backward[
    dtype: DType
](
    mut residual: List[Scalar[dtype]],
    mut scale: List[Scalar[dtype]],
    mut out_grad: List[Scalar[dtype]],
    mut inv_rms: List[Float32],
    mut input_grad: List[Scalar[dtype]],
    mut scale_grad: List[Float32],
    batch: Int,
    width: Int,
    mut status: List[Int32],
):
    var row_errors = List[UInt8](length=batch, fill=UInt8(0))
    var res_p = residual.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sc_p = scale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dy_p = out_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var inv_p = inv_rms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dx_p = input_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dsc_p = scale_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_p = row_errors.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def input_worker(
        row: Int,
    ) {
        imm res_p, imm sc_p, imm dy_p, imm inv_p, imm dx_p, imm err_p, imm width
    }:
        if not rms_norm_input_gradient_row[dtype](
            row, res_p, sc_p, dy_p, inv_p, dx_p, width
        ):
            err_p.unsafe_offset(row)[] = UInt8(1)

    def scale_worker(
        feature: Int,
    ) {imm res_p, imm dy_p, imm inv_p, imm dsc_p, imm batch, imm width}:
        rms_norm_scale_gradient_feature[dtype](
            feature, res_p, dy_p, inv_p, dsc_p, batch, width
        )

    dispatch_cpu_work(input_worker, batch)
    dispatch_cpu_work(scale_worker, width)
    record_cpu_flags(row_errors, status)
    scan_cpu_finite[dtype](input_grad, batch * width, status)
    scan_cpu_finite[DType.float32](scale_grad, width, status)


def cpu_swiglu_backward[
    dtype: DType
](
    mut up: List[Scalar[dtype]],
    mut gate: List[Scalar[dtype]],
    mut out_grad: List[Scalar[dtype]],
    mut up_grad: List[Scalar[dtype]],
    mut gate_grad: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var up_p = up.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var gt_p = gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dy_p = out_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dup_p = up_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dgt_p = gate_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm up_p, imm gt_p, imm dy_p, imm dup_p, imm dgt_p}:
        _ = task
        for idx in range(start, end):
            swiglu_backward_element[dtype](idx, up_p, gt_p, dy_p, dup_p, dgt_p)

    _ = dispatch_cpu_ranges(worker, count)
    scan_cpu_finite[dtype](up_grad, count, status)
    scan_cpu_finite[dtype](gate_grad, count, status)


def cpu_residual_backward[
    dtype: DType
](
    mut out_grad: List[Scalar[dtype]],
    mut bypass_grad: List[Scalar[dtype]],
    mut down_grad: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var dy_p = out_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var byp_p = bypass_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dwn_p = down_grad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm dy_p, imm byp_p, imm dwn_p}:
        _ = task
        for idx in range(start, end):
            residual_backward_element[dtype](idx, dy_p, byp_p, dwn_p)

    _ = dispatch_cpu_ranges(worker, count)
    scan_cpu_finite[dtype](bypass_grad, count, status)
    scan_cpu_finite[dtype](down_grad, count, status)


def cpu_add_gradients[
    dtype: DType
](
    mut left: List[Scalar[dtype]],
    mut right: List[Scalar[dtype]],
    mut result: List[Scalar[dtype]],
    count: Int,
    mut status: List[Int32],
):
    if count <= 0:
        return
    var left_p = left.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var right_p = right.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var res_p = result.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm left_p, imm right_p, imm res_p}:
        _ = task
        for idx in range(start, end):
            add_gradients_element[dtype](idx, left_p, right_p, res_p)

    _ = dispatch_cpu_ranges(worker, count)
    scan_cpu_finite[dtype](result, count, status)
