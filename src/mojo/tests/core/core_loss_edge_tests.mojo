"""Numeric edge tests for shipping CPU MSE and softmax-cross-entropy ops."""

from std.collections import List
from std.math import exp, log, log1p
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.cpu_backend_ops import (
    cpu_cross_entropy_loss_backward,
    cpu_cross_entropy_loss_forward,
    cpu_mse_loss_backward,
    cpu_mse_loss_forward,
)
from kamerton_mojo.engine.device_backend import (
    STATUS_CLASS_INDEX_OUT_OF_RANGE,
    STATUS_NON_FINITE,
)
from kamerton_mojo.kernels.core.loss_kernels import (
    mean_squared_error_backward_element,
    softmax_cross_entropy_backward_element,
)
from tests.core.core_edge_test_support import (
    assert_bf16_bits,
    assert_f32_bits,
    bf16_from_bits,
    f32_from_bits,
)
from tests.tensor_view_support import _assert_fp32_scalar_within_ulp


def test_should_preserve_exact_mse_values_subnormals_and_bf16_rne_when_mse_runs() raises:
    # Given: Exact fp32/bf16 MSE forward inputs, subnormal & -0 squared errors,
    # and backward RNE midpoint / subnormal / negative-zero cases.
    var pred_f = List[Float32](
        [Float32(1), Float32(3), Float32(-1), Float32(1)]
    )
    var targ_f = List[Float32]([Float32(0), Float32(1), Float32(1), Float32(1)])
    var loss_f = List[Float32]([Float32(0)])
    var pred_b = bf16_from_bits([UInt16(0x3F80), UInt16(0x4040)])
    var targ_b = bf16_from_bits([UInt16(0), UInt16(0x3F80)])
    var loss_b = List[Float32]([Float32(0)])
    var sub_src = f32_from_bits([UInt32(0x1C800000)])
    var pos_zero = List[Float32]([Float32(0)])
    var neg_zero = f32_from_bits([UInt32(0x80000000)])
    var loss_sub = List[Float32]([Float32(0)])
    var loss_nz = List[Float32]([Float32(0)])
    var grad_nz = List[Float32]([Float32(0)])
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU MSE forward/backward and exact-upstream element reverse run.
    cpu_mse_loss_forward[DType.float32](pred_f, targ_f, loss_f, 4, status)
    cpu_mse_loss_forward[DType.bfloat16](pred_b, targ_b, loss_b, 2, status)
    cpu_mse_loss_forward[DType.float32](sub_src, pos_zero, loss_sub, 1, status)
    cpu_mse_loss_forward[DType.float32](neg_zero, pos_zero, loss_nz, 1, status)
    cpu_mse_loss_backward[DType.float32](neg_zero, pos_zero, grad_nz, 1, status)
    var mid_p = bf16_from_bits([UInt16(0x3F80)])
    var mid_t = bf16_from_bits([UInt16(0)])
    var mid_g = List[BFloat16]([BFloat16(0)])
    var sub_p_f = f32_from_bits([UInt32(1)])
    var sub_g_f = List[Float32]([Float32(0)])
    var sub_p_b = bf16_from_bits([UInt16(1)])
    var sub_g_b = List[BFloat16]([BFloat16(0)])
    var ok_mid = mean_squared_error_backward_element[DType.bfloat16](
        0,
        mid_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        mid_t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        mid_g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        bitcast[DType.float32](UInt32(0x3F808000)),
    )
    var ok_sf = mean_squared_error_backward_element[DType.float32](
        0,
        sub_p_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        pos_zero.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        sub_g_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        Float32(0.5),
    )
    var ok_sb = mean_squared_error_backward_element[DType.bfloat16](
        0,
        sub_p_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        mid_t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        sub_g_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        Float32(0.5),
    )
    # Then: Exact fp32/bf16 losses, RNE midpoint, subnormals, and -0 sign survive.
    assert_equal(status[0], Int32(0))
    assert_equal(ok_mid, True)
    assert_equal(ok_sf, True)
    assert_equal(ok_sb, True)
    assert_f32_bits(loss_f, [UInt32(0x40100000)])
    assert_f32_bits(loss_b, [UInt32(0x40200000)])
    assert_f32_bits(loss_sub, [UInt32(0x00000200)])
    assert_f32_bits(loss_nz, [UInt32(0)])
    assert_f32_bits(grad_nz, [UInt32(0x80000000)])
    assert_bf16_bits(mid_g, [UInt16(0x4000)])
    assert_f32_bits(sub_g_f, [UInt32(1)])
    assert_bf16_bits(sub_g_b, [UInt16(1)])


def test_should_refuse_every_mse_overflow_and_nonfinite_stage_when_inputs_overflow() raises:
    # Given: Inputs overflowing difference, square, ordered sum, doubled error,
    # late upstream multiply, and nonfinite prediction or upstream gradient.
    var max_f = f32_from_bits([UInt32(0x7F7FFFFF)])
    var nmax_f = f32_from_bits([UInt32(0xFF7FFFFF)])
    var zero_f = List[Float32]([Float32(0)])
    var four_big = f32_from_bits(
        [
            UInt32(0x5F000000),
            UInt32(0x5F000000),
            UInt32(0x5F000000),
            UInt32(0x5F000000),
        ]
    )
    var four_z = List[Float32](length=4, fill=Float32(0))
    var inf_p = f32_from_bits([UInt32(0x3F800000), UInt32(0x7F800000)])
    var two_z = List[Float32](length=2, fill=Float32(0))
    var loss = List[Float32]([Float32(0)])
    var grad = List[Float32]([Float32(0)])
    var st_diff = List[Int32]([Int32(0)])
    var st_sq = List[Int32]([Int32(0)])
    var st_sum = List[Int32]([Int32(0)])
    var st_inf = List[Int32]([Int32(0)])
    var st_b_diff = List[Int32]([Int32(0)])
    var st_b_dbl = List[Int32]([Int32(0)])
    # When: Each forward and reverse arithmetic boundary executes.
    cpu_mse_loss_forward[DType.float32](max_f, nmax_f, loss, 1, st_diff)
    cpu_mse_loss_forward[DType.float32](max_f, zero_f, loss, 1, st_sq)
    cpu_mse_loss_forward[DType.float32](four_big, four_z, loss, 4, st_sum)
    cpu_mse_loss_forward[DType.float32](inf_p, two_z, loss, 2, st_inf)
    cpu_mse_loss_backward[DType.float32](max_f, nmax_f, grad, 1, st_b_diff)
    cpu_mse_loss_backward[DType.float32](max_f, zero_f, grad, 1, st_b_dbl)
    var late_p = f32_from_bits([UInt32(0x3F800000), UInt32(0x7EFFFFFF)])
    var late_g = List[Float32](length=2, fill=Float32(0))
    var ok_late = mean_squared_error_backward_element[DType.float32](
        1,
        late_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        two_z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        late_g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        2,
        Float32(4),
    )
    var ok_up_inf = mean_squared_error_backward_element[DType.float32](
        0,
        late_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        two_z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        late_g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        bitcast[DType.float32](UInt32(0x7F800000)),
    )
    # Then: Every forward and reverse overflow/nonfinite stage is detected.
    assert_equal(st_diff[0], STATUS_NON_FINITE)
    assert_equal(st_sq[0], STATUS_NON_FINITE)
    assert_equal(st_sum[0], STATUS_NON_FINITE)
    assert_equal(st_inf[0], STATUS_NON_FINITE)
    assert_equal(st_b_diff[0], STATUS_NON_FINITE)
    assert_equal(st_b_dbl[0], STATUS_NON_FINITE)
    assert_equal(ok_late, False)
    assert_equal(ok_up_inf, False)


def test_should_preserve_log_two_subnormals_and_three_col_tails_when_ce_forward_runs() raises:
    # Given: Equal max-finite and 2**64 logits, signed-zero logits, underflow-near
    # [0, -100] logits, and 3-column tied-max & small-tail rows.
    var max_logits = f32_from_bits([UInt32(0x7F7FFFFF), UInt32(0x7F7FFFFF)])
    var big_logits = f32_from_bits([UInt32(0x5F800000), UInt32(0x5F800000)])
    var sz_logits = f32_from_bits([UInt32(0x80000000), UInt32(0)])
    var sub_logits = List[Float32]([Float32(0), Float32(-100)])
    var tied3 = List[Float32]([Float32(0), Float32(0), Float32(-2)])
    var tail3 = List[Float32]([Float32(0), Float32(-10), Float32(-12)])
    var cls0 = List[UInt32]([UInt32(0)])
    var p_max = List[Float32](length=2, fill=Float32(0))
    var p_big = List[Float32](length=2, fill=Float32(0))
    var p_sz = List[Float32](length=2, fill=Float32(0))
    var p_sub = List[Float32](length=2, fill=Float32(0))
    var p3 = List[Float32](length=3, fill=Float32(0))
    var l_max = List[Float32]([Float32(0)])
    var l_big = List[Float32]([Float32(0)])
    var l_sz = List[Float32]([Float32(0)])
    var l_sub = List[Float32]([Float32(0)])
    var l_tied = List[Float32]([Float32(0)])
    var l_tail = List[Float32]([Float32(0)])
    var status = List[Int32]([Int32(0)])
    # When: Pure-binary32 log1p stable cross-entropy runs on every edge row.
    cpu_cross_entropy_loss_forward[DType.float32](
        max_logits, cls0, p_max, l_max, 1, 2, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        big_logits, cls0, p_big, l_big, 1, 2, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        sz_logits, cls0, p_sz, l_sz, 1, 2, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        sub_logits, cls0, p_sub, l_sub, 1, 2, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        tied3, cls0, p3, l_tied, 1, 3, status
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        tail3, cls0, p3, l_tail, 1, 3, status
    )
    # Then: Equal large logits retain exact log(2), subnormals survive, and tails hold.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(p_max, [UInt32(0x3F000000), UInt32(0x3F000000)])
    assert_f32_bits(l_max, [UInt32(0x3F317218)])
    assert_f32_bits(p_big, [UInt32(0x3F000000), UInt32(0x3F000000)])
    assert_f32_bits(l_big, [UInt32(0x3F317218)])
    assert_f32_bits(p_sz, [UInt32(0x3F000000), UInt32(0x3F000000)])
    assert_f32_bits(l_sz, [UInt32(0x3F317218)])
    assert_f32_bits(p_sub, [UInt32(0x3F800000), UInt32(0x0000001B)])
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](l_sub[0]))],
        log1p(exp(Float64(-100.0))),
        UInt64(0),
    )
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](l_tied[0]))],
        log(Float64(2.0) + exp(Float64(-2.0))),
        UInt64(1),
    )
    _assert_fp32_scalar_within_ulp(
        [UInt64(bitcast[DType.uint32](l_tail[0]))],
        log1p(exp(Float64(-10.0)) + exp(Float64(-12.0))),
        UInt64(1),
    )


def test_should_keep_fp32_probability_into_bf16_reverse_and_preserve_subnormals_when_ce_runs() raises:
    # Given: Non-half bf16 logits distinguishing retained fp32 probability (0xBED1)
    # from pre-rounded probability (0xBED0), plus subnormal/signed-zero reverse edges.
    var logits_b = bf16_from_bits([UInt16(0), UInt16(0xBEC0)])
    var cls0 = List[UInt32]([UInt32(0)])
    var prob = List[Float32](length=2, fill=Float32(0))
    var loss = List[Float32]([Float32(0)])
    var dlog_b = List[BFloat16](length=2, fill=BFloat16(0))
    var sub_pf = f32_from_bits([UInt32(0x3F800000), UInt32(1)])
    var sub_gf = List[Float32](length=2, fill=Float32(0))
    var sub_pb = f32_from_bits([UInt32(0x3F800000), UInt32(0x00010000)])
    var sub_gb = List[BFloat16](length=2, fill=BFloat16(0))
    var nz_p = f32_from_bits([UInt32(0x3F800000), UInt32(0x80000000)])
    var nz_g = List[Float32](length=2, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: BF16 forward retains fp32 probabilities into bf16 reverse and edge reverses run.
    cpu_cross_entropy_loss_forward[DType.bfloat16](
        logits_b, cls0, prob, loss, 1, 2, status
    )
    cpu_cross_entropy_loss_backward[DType.bfloat16](
        prob, cls0, dlog_b, 1, 2, status
    )
    cpu_cross_entropy_loss_backward[DType.float32](
        sub_pf, cls0, sub_gf, 1, 2, status
    )
    cpu_cross_entropy_loss_backward[DType.bfloat16](
        sub_pb, cls0, sub_gb, 1, 2, status
    )
    cpu_cross_entropy_loss_backward[DType.float32](
        nz_p, cls0, nz_g, 1, 2, status
    )
    # Then: Retained fp32 probabilities yield 0xBED1 and subnormals/-0 survive.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(prob, [UInt32(0x3F17B900), UInt32(0x3ED08E02)])
    assert_bf16_bits(dlog_b, [UInt16(0xBED1), UInt16(0x3ED1)])
    assert_f32_bits(sub_gf, [UInt32(0), UInt32(1)])
    assert_bf16_bits(sub_gb, [UInt16(0), UInt16(1)])
    assert_f32_bits(nz_g, [UInt32(0), UInt32(0x80000000)])


def test_should_enforce_class_before_nonfinite_and_refuse_ce_overflows_when_invalid() raises:
    # Given: Nonfinite logits paired with out-of-range vs valid classes, two-row
    # loss-sum overflow, late nonfinite probability, and late upstream multiply overflow.
    var bad_logits = f32_from_bits(
        [UInt32(0), UInt32(0), UInt32(0), UInt32(0x7F800000)]
    )
    var bad_cls = List[UInt32]([UInt32(0), UInt32(2)])
    var ok_cls = List[UInt32]([UInt32(0), UInt32(1)])
    var ov_logits = f32_from_bits(
        [UInt32(0x7F7FFFFF), UInt32(0), UInt32(0x7F7FFFFF), UInt32(0)]
    )
    var ov_cls = List[UInt32]([UInt32(1), UInt32(1)])
    var prob4 = List[Float32](length=4, fill=Float32(0))
    var loss = List[Float32]([Float32(0)])
    var st_cls = List[Int32]([Int32(0)])
    var st_inf = List[Int32]([Int32(0)])
    var st_sum = List[Int32]([Int32(0)])
    var st_nan_p = List[Int32]([Int32(0)])
    var nan_p = f32_from_bits([UInt32(0x3F000000), UInt32(0x7FC00000)])
    var cls0 = List[UInt32]([UInt32(0)])
    var dlog2 = List[Float32](length=2, fill=Float32(0))
    var ov_p = f32_from_bits([UInt32(0), UInt32(0x7F7FFFFF)])
    # When: Invalid class precedence, finite-loss sum overflow, and reverse errors run.
    cpu_cross_entropy_loss_forward[DType.float32](
        bad_logits, bad_cls, prob4, loss, 2, 2, st_cls
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        bad_logits, ok_cls, prob4, loss, 2, 2, st_inf
    )
    cpu_cross_entropy_loss_forward[DType.float32](
        ov_logits, ov_cls, prob4, loss, 2, 2, st_sum
    )
    cpu_cross_entropy_loss_backward[DType.float32](
        nan_p, cls0, dlog2, 1, 2, st_nan_p
    )
    var ok_ov = softmax_cross_entropy_backward_element[
        DType.float32, DType.float32
    ](
        1,
        ov_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        cls0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        dlog2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        2,
        Float32(2),
    )
    var ok_zero = softmax_cross_entropy_backward_element[
        DType.float32, DType.float32
    ](
        0,
        ov_p.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        cls0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        dlog2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        1,
        2,
        Float32(0),
    )
    # Then: Class range takes precedence over nonfinite; every overflow is refused.
    assert_equal(st_cls[0], STATUS_CLASS_INDEX_OUT_OF_RANGE)
    assert_equal(st_inf[0], STATUS_NON_FINITE)
    assert_equal(st_sum[0], STATUS_NON_FINITE)
    assert_equal(st_nan_p[0], STATUS_NON_FINITE)
    assert_equal(ok_ov, False)
    assert_equal(ok_zero, True)
    assert_equal(bitcast[DType.uint32](dlog2[0]), UInt32(0x80000000))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
