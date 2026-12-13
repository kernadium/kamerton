"""Runtime BDD tests for single-source shipping CPU kernel ops."""

from std.collections import List
from std.math import exp, log, log1p, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from kamerton_mojo.engine.cpu_backend_ops import (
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
    cpu_residual_forward,
    cpu_rms_norm_forward,
    cpu_swiglu_forward,
)
from kamerton_mojo.engine.device_backend import BatchWidth, STATUS_NON_FINITE
from tests.tensor_view_support import _assert_fp32_scalar_within_ulp


def _ordered_f32_ulp_key(bits: UInt32) -> UInt32:
    if (bits & UInt32(0x80000000)) != 0:
        return ~bits
    return bits ^ UInt32(0x80000000)


def _assert_f32_within_ulp(
    actual_val: Float32, expected: Float64, max_ulp: UInt64
) raises:
    var actual = bitcast[DType.uint32](actual_val)
    var expected_bits = bitcast[DType.uint32](Float32(expected))
    assert_true((actual & UInt32(0x7F800000)) < UInt32(0x7F800000))
    assert_true((expected_bits & UInt32(0x7F800000)) < UInt32(0x7F800000))
    var lhs = UInt64(_ordered_f32_ulp_key(actual))
    var rhs = UInt64(_ordered_f32_ulp_key(expected_bits))
    var diff = lhs - rhs if lhs >= rhs else rhs - lhs
    assert_true(diff <= max_ulp)


def _ordered_bf16_ulp_key(bits: UInt16) -> UInt16:
    if (bits & UInt16(0x8000)) != 0:
        return ~bits
    return bits ^ UInt16(0x8000)


def _assert_bf16_within_ulp(
    actual_val: BFloat16, expected: Float64, max_ulp: UInt64
) raises:
    var expected_f32_bits = bitcast[DType.uint32](Float32(expected))
    var bias = UInt32(0x7FFF) + ((expected_f32_bits >> 16) & UInt32(1))
    var expected_bf16 = UInt16((expected_f32_bits + bias) >> 16)
    var actual = bitcast[DType.uint16](actual_val)
    assert_true((actual & UInt16(0x7F80)) < UInt16(0x7F80))
    assert_true((expected_bf16 & UInt16(0x7F80)) < UInt16(0x7F80))
    var lhs = UInt64(_ordered_bf16_ulp_key(actual))
    var rhs = UInt64(_ordered_bf16_ulp_key(expected_bf16))
    var diff = lhs - rhs if lhs >= rhs else rhs - lhs
    assert_true(diff <= max_ulp)


def _patterned_value(idx: Int, offset: Int) -> Float32:
    return Float32(((idx + offset) % 19) - 9) * Float32(0.125)


def _patterned_buf[
    dtype: DType
](count: Int, offset: Int) -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]](capacity=count)
    for idx in range(count):
        out.append(Scalar[dtype](_patterned_value(idx, offset)))
    return out^


def _assert_core_rmsnorm_reference(
    width: Int,
    ms_a: List[Float32],
    inv_a: List[Float32],
    norm_a: List[Float32],
    dx_f: List[Float32],
) raises:
    var row = 17
    var col = 23
    var ms = Float64(0.0)
    var dot = Float64(0.0)
    for col_idx in range(width):
        var xv = Float64(_patterned_value(row * width + col_idx, 1))
        var sv = Float64(_patterned_value(col_idx, 3))
        var dv = Float64(_patterned_value(row * width + col_idx, 5))
        ms += xv * xv
        dot += dv * sv * xv
    ms /= Float64(width)
    var inv = Float64(1.0) / sqrt(ms + Float64(1e-5))
    var x0 = Float64(_patterned_value(row * width + col, 1))
    var g0 = Float64(_patterned_value(col, 3))
    var dy0 = Float64(_patterned_value(row * width + col, 5))
    _assert_f32_within_ulp(ms_a[row], ms, UInt64(2))
    _assert_f32_within_ulp(inv_a[row], inv, UInt64(2))
    _assert_f32_within_ulp(norm_a[row * width + col], x0 * inv * g0, UInt64(2))
    _assert_f32_within_ulp(
        dx_f[row * width + col],
        inv * (dy0 * g0 - x0 * (dot / Float64(width)) * inv * inv),
        UInt64(4),
    )


def _assert_core_elementwise_and_silu_reference(
    rows: Int,
    width: Int,
    sw_fwd: List[BFloat16],
    sw_dup: List[BFloat16],
    sw_dgt: List[BFloat16],
    res_fwd: List[BFloat16],
    bias_g: List[Float32],
) raises:
    var idx = 13 * width + 19
    var up_v = Float64(_patterned_value(idx, 2))
    var gt_v = Float64(_patterned_value(idx, 6))
    var sig = Float64(1.0) / (Float64(1.0) + exp(-gt_v))
    var silu_g = gt_v * sig
    var dsilu_g = sig * (Float64(1.0) + gt_v * (Float64(1.0) - sig))
    _assert_bf16_within_ulp(sw_fwd[idx], up_v * silu_g, UInt64(1))
    _assert_bf16_within_ulp(sw_dup[idx], up_v * silu_g, UInt64(1))
    _assert_bf16_within_ulp(sw_dgt[idx], up_v * up_v * dsilu_g, UInt64(1))
    _assert_bf16_within_ulp(res_fwd[idx], up_v + gt_v, UInt64(1))
    var expected_bias = Float64(0.0)
    for r_idx in range(rows):
        expected_bias += Float64(_patterned_value(r_idx * width + 19, 6))
    _assert_f32_within_ulp(bias_g[19], expected_bias, UInt64(4))


def test_should_match_binary64_and_repeat_bit_exactly_when_core_graph_ops_execute() raises:
    # Given: Multi-core fp32 and bf16 buffers across all shipping CPU graph ops.
    var rows = 64
    var width = 128
    var total = rows * width
    var dims = BatchWidth(rows, width)
    var x_f = _patterned_buf[DType.float32](total, 1)
    var sc_f = _patterned_buf[DType.float32](width, 3)
    var dy_f = _patterned_buf[DType.float32](total, 5)
    var x_b = _patterned_buf[DType.bfloat16](total, 2)
    var dy_b = _patterned_buf[DType.bfloat16](total, 6)
    var norm_a = List[Float32](length=total, fill=Float32(0))
    var norm_b = List[Float32](length=total, fill=Float32(0))
    var ms_a = List[Float32](length=rows, fill=Float32(0))
    var ms_b = List[Float32](length=rows, fill=Float32(0))
    var inv_a = List[Float32](length=rows, fill=Float32(0))
    var inv_b = List[Float32](length=rows, fill=Float32(0))
    var dx_f = List[Float32](length=total, fill=Float32(0))
    var dsc_f = List[Float32](length=width, fill=Float32(0))
    var sw_fwd = List[BFloat16](length=total, fill=BFloat16(0))
    var sw_dup = List[BFloat16](length=total, fill=BFloat16(0))
    var sw_dgt = List[BFloat16](length=total, fill=BFloat16(0))
    var res_fwd = List[BFloat16](length=total, fill=BFloat16(0))
    var res_byp = List[BFloat16](length=total, fill=BFloat16(0))
    var res_dwn = List[BFloat16](length=total, fill=BFloat16(0))
    var bias_g = List[Float32](length=width, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU forward/backward ops execute across physical cores.
    cpu_rms_norm_forward[DType.float32](
        x_f, sc_f, norm_a, ms_a, inv_a, dims, Float32(1e-5), status
    )
    cpu_rms_norm_forward[DType.float32](
        x_f, sc_f, norm_b, ms_b, inv_b, dims, Float32(1e-5), status
    )
    cpu_rms_norm_backward[DType.float32](
        x_f, sc_f, dy_f, inv_a, dx_f, dsc_f, rows, width, status
    )
    cpu_swiglu_forward[DType.bfloat16](x_b, dy_b, sw_fwd, total, status)
    var x_b_grad = x_b.copy()
    cpu_swiglu_backward[DType.bfloat16](
        x_b, dy_b, x_b_grad, sw_dup, sw_dgt, total, status
    )
    cpu_residual_forward[DType.bfloat16](x_b, dy_b, res_fwd, total, status)
    cpu_residual_backward[DType.bfloat16](dy_b, res_byp, res_dwn, total, status)
    cpu_output_bias_backward[DType.bfloat16](dy_b, bias_g, rows, width, status)
    # Then: Status stays zero, repeats are bit-exact, and binary64 references match.
    assert_equal(status[0], Int32(0))
    assert_equal(norm_a, norm_b)
    assert_equal(ms_a, ms_b)
    assert_equal(inv_a, inv_b)
    assert_equal(res_byp, res_dwn)
    _assert_core_rmsnorm_reference(width, ms_a, inv_a, norm_a, dx_f)
    _assert_core_elementwise_and_silu_reference(
        rows, width, sw_fwd, sw_dup, sw_dgt, res_fwd, bias_g
    )


def test_should_match_binary64_and_pure_log1p_when_core_loss_ops_execute() raises:
    # Given: Softmax-CE subnormal-tail, tied-max, and multi-row bf16 MSE/CE buffers.
    var sub_logits = List[Float32]([Float32(0), Float32(-100)])
    var tied_logits = List[Float32]([Float32(5), Float32(5)])
    var single_cls = List[UInt32]([UInt32(0)])
    var sub_prob = List[Float32](length=2, fill=Float32(0))
    var tied_prob = List[Float32](length=2, fill=Float32(0))
    var sub_loss = List[Float32]([Float32(0)])
    var tied_loss = List[Float32]([Float32(0)])
    var status = List[Int32]([Int32(0)])
    # When: Pure-log1p cross-entropy and multi-row bf16 loss ops execute.
    cpu_cross_entropy_loss_forward[DType.float32](
        sub_logits, single_cls, sub_prob, sub_loss, 1, 2, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        tied_logits, single_cls, tied_prob, tied_loss, 1, 2, status
    )
    assert_equal(status[0], Int32(0))
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](sub_loss[0]))],
        log1p(exp(Float64(-100.0))),
        UInt64(0),
    )
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](tied_loss[0]))],
        log(Float64(2.0)),
        UInt64(1),
    )
    var rows = 64
    var width = 128
    var total = rows * width
    var logits = _patterned_buf[DType.bfloat16](total, 7)
    var target = _patterned_buf[DType.bfloat16](total, 11)
    var classes = List[UInt32](capacity=rows)
    for row in range(rows):
        classes.append(UInt32(row % width))
    var probs = List[Float32](length=total, fill=Float32(0))
    var ce_loss = List[Float32]([Float32(0)])
    var ce_grad = List[BFloat16](length=total, fill=BFloat16(0))
    var mse_loss = List[Float32]([Float32(0)])
    var mse_grad = List[BFloat16](length=total, fill=BFloat16(0))
    cpu_cross_entropy_loss_forward[DType.bfloat16](
        logits, classes, probs, ce_loss, rows, width, status
    )
    cpu_cross_entropy_loss_backward[DType.bfloat16](
        probs, classes, ce_grad, rows, width, status
    )
    cpu_mse_loss_forward[DType.bfloat16](
        logits, target, mse_loss, total, status
    )
    cpu_mse_loss_backward[DType.bfloat16](
        logits, target, mse_grad, total, status
    )
    # Then: Subnormal-tail, tied-max, and multi-row loss outputs match binary64.
    assert_equal(status[0], Int32(0))
    var mse_sum = Float64(0.0)
    for idx in range(total):
        var diff_v = Float64(_patterned_value(idx, 7)) - Float64(
            _patterned_value(idx, 11)
        )
        mse_sum += diff_v * diff_v
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](mse_loss[0]))],
        mse_sum / Float64(total),
        UInt64(8),
    )
    var spot = 11 * width + 17
    var d_spot = Float64(_patterned_value(spot, 7)) - Float64(
        _patterned_value(spot, 11)
    )
    _assert_bf16_within_ulp(
        mse_grad[spot], Float64(2.0) * d_spot / Float64(total), UInt64(1)
    )


def test_should_record_nonfinite_status_when_core_cpu_workers_overflow() raises:
    # Given: Finite-input overflow fixtures across parallel CPU forward/backward ops.
    var rows = 72
    var width = 64
    var total = rows * width
    var fp32_hi = _patterned_buf[DType.float32](total, 1)
    fp32_hi[4100] = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var fp32_lo = _patterned_buf[DType.float32](total, 2)
    fp32_lo[4100] = bitcast[DType.float32](UInt32(0xFF7FFFFF))
    var bf16_hi = _patterned_buf[DType.bfloat16](total, 1)
    bf16_hi[4100] = bitcast[DType.bfloat16](UInt16(0x7F7F))
    var scale_f = _patterned_buf[DType.float32](width, 3)
    var rms_ov = _patterned_buf[DType.float32](total, 1)
    rms_ov[37 * width + 5] = Float32(1e25)
    var out_f = List[Float32](length=total, fill=Float32(0))
    var out_b = List[BFloat16](length=total, fill=BFloat16(0))
    var ms = List[Float32](length=rows, fill=Float32(0))
    var inv = List[Float32](length=rows, fill=Float32(0))
    var st1 = List[Int32]([Int32(0)])
    var st2 = List[Int32]([Int32(0)])
    var st3 = List[Int32]([Int32(0)])
    var st4 = List[Int32]([Int32(0)])
    # When: Overflowing residual, RMSNorm, and MSE backward execute.
    var fp32_hi_rhs = fp32_hi.copy()
    var bf16_hi_rhs = bf16_hi.copy()
    cpu_residual_forward[DType.float32](fp32_hi, fp32_hi_rhs, out_f, total, st1)
    cpu_residual_forward[DType.bfloat16](
        bf16_hi, bf16_hi_rhs, out_b, total, st2
    )
    cpu_rms_norm_forward[DType.float32](
        rms_ov,
        scale_f,
        out_f,
        ms,
        inv,
        BatchWidth(rows, width),
        Float32(1e-5),
        st3,
    )
    cpu_mse_loss_backward[DType.float32](fp32_hi, fp32_lo, out_f, total, st4)
    # Then: Every overflowing worker records STATUS_NON_FINITE.
    assert_equal(st1[0], STATUS_NON_FINITE)
    assert_equal(st2[0], STATUS_NON_FINITE)
    assert_equal(st3[0], STATUS_NON_FINITE)
    assert_equal(st4[0], STATUS_NON_FINITE)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
