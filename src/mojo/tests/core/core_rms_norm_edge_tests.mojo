"""Numeric edge tests for shipping CPU RMSNorm forward and backward ops."""

from std.collections import List
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.cpu_backend_ops import cpu_rms_norm_backward
from kamerton_mojo.engine.cpu_forward_ops import cpu_rms_norm_forward
from kamerton_mojo.engine.device_backend import BatchWidth, STATUS_NON_FINITE
from tests.core.core_edge_test_support import (
    assert_bf16_bits,
    assert_f32_bits,
    bf16_from_bits,
    f32_from_bits,
)


def test_should_normalize_exactly_and_keep_fp32_statistics_when_rmsnorm_forward_runs() raises:
    # Given: Exact root-four rows in fp32 and bf16 with epsilon 3.5.
    var res_f = List[Float32]([Float32(3), Float32(4), Float32(4), Float32(3)])
    var sc_f = List[Float32]([Float32(2), Float32(0.5)])
    var norm_f = List[Float32](length=4, fill=Float32(0))
    var ms_f = List[Float32](length=2, fill=Float32(0))
    var inv_f = List[Float32](length=2, fill=Float32(0))
    var res_b = bf16_from_bits([UInt16(0x4040), UInt16(0x4080)])
    var sc_b = bf16_from_bits([UInt16(0x3F80), UInt16(0x3F80)])
    var norm_b = List[BFloat16](length=2, fill=BFloat16(0))
    var ms_b = List[Float32](length=1, fill=Float32(0))
    var inv_b = List[Float32](length=1, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: Both storage routes run shipping CPU RMSNorm forward.
    cpu_rms_norm_forward[DType.float32](
        res_f, sc_f, norm_f, ms_f, inv_f, BatchWidth(2, 2), Float32(3.5), status
    )
    cpu_rms_norm_forward[DType.bfloat16](
        res_b, sc_b, norm_b, ms_b, inv_b, BatchWidth(1, 2), Float32(3.5), status
    )
    # Then: Only normalized output rounds to bf16; retained statistics stay exact fp32.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        norm_f,
        [
            UInt32(0x3FC00000),
            UInt32(0x3F000000),
            UInt32(0x40000000),
            UInt32(0x3EC00000),
        ],
    )
    assert_f32_bits(ms_f, [UInt32(0x41480000), UInt32(0x41480000)])
    assert_f32_bits(inv_f, [UInt32(0x3E800000), UInt32(0x3E800000)])
    assert_bf16_bits(norm_b, [UInt16(0x3F40), UInt16(0x3F80)])
    assert_f32_bits(ms_b, [UInt32(0x41480000)])
    assert_f32_bits(inv_b, [UInt32(0x3E800000)])


def test_should_preserve_subnormal_activations_and_gradients_when_rmsnorm_runs() raises:
    # Given: Minimum subnormals in fp32 and bf16 for RMSNorm forward and reverse.
    var sub_f = f32_from_bits([UInt32(1)])
    var one_f = List[Float32]([Float32(1)])
    var inv_one_f = List[Float32]([Float32(1)])
    var zero_f = List[Float32]([Float32(0)])
    var sub_b = bf16_from_bits([UInt16(1)])
    var one_b = bf16_from_bits([UInt16(0x3F80)])
    var zero_b = bf16_from_bits([UInt16(0)])
    var norm_f = List[Float32](length=1, fill=Float32(0))
    var norm_b = List[BFloat16](length=1, fill=BFloat16(0))
    var ms_f = List[Float32](length=1, fill=Float32(0))
    var inv_f = List[Float32](length=1, fill=Float32(0))
    var ms_b = List[Float32](length=1, fill=Float32(0))
    var inv_b = List[Float32](length=1, fill=Float32(0))
    var dx_f = List[Float32](length=1, fill=Float32(0))
    var dx_b = List[BFloat16](length=1, fill=BFloat16(0))
    var dsc_f = List[Float32](length=1, fill=Float32(0))
    var dsc_b = List[Float32](length=1, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: Unit-root forward and zero-residual reverse execute on both routes.
    cpu_rms_norm_forward[DType.float32](
        sub_f, one_f, norm_f, ms_f, inv_f, BatchWidth(1, 1), Float32(1), status
    )
    cpu_rms_norm_forward[DType.bfloat16](
        sub_b, one_b, norm_b, ms_b, inv_b, BatchWidth(1, 1), Float32(1), status
    )
    cpu_rms_norm_backward[DType.float32](
        zero_f, one_f, sub_f, inv_one_f, dx_f, dsc_f, 1, 1, status
    )
    cpu_rms_norm_backward[DType.bfloat16](
        zero_b, one_b, sub_b, inv_one_f, dx_b, dsc_b, 1, 1, status
    )
    # Then: No subnormal activation or input gradient flushes to zero.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(norm_f, [UInt32(1)])
    assert_f32_bits(ms_f, [UInt32(0)])
    assert_f32_bits(inv_f, [UInt32(0x3F800000)])
    assert_bf16_bits(norm_b, [UInt16(1)])
    assert_f32_bits(dx_f, [UInt32(1)])
    assert_bf16_bits(dx_b, [UInt16(1)])


def test_should_retain_unrounded_fp32_statistics_when_bf16_rmsnorm_reverses() raises:
    # Given: BF16 residuals 1 and 129/128 whose mean square and inv_rms exceed bf16
    # precision, plus a 3-row scale-gradient KAT rejecting per-add bf16 rounding.
    var res = bf16_from_bits([UInt16(0x3F80), UInt16(0x3F81)])
    var scale = bf16_from_bits([UInt16(0x3F80), UInt16(0x3F80)])
    var grad = bf16_from_bits([UInt16(0x3F80), UInt16(0)])
    var norm = List[BFloat16](length=2, fill=BFloat16(0))
    var mean_sq = List[Float32](length=1, fill=Float32(0))
    var inv_rms = List[Float32](length=1, fill=Float32(0))
    var dx_b = List[BFloat16](length=2, fill=BFloat16(0))
    var dsc_b = List[Float32](length=2, fill=Float32(0))
    var kat_res = bf16_from_bits(
        [UInt16(0x4014), UInt16(0xBFB7), UInt16(0xBF5C)]
    )
    var kat_sc = bf16_from_bits([UInt16(0x3F80)])
    var kat_dy = bf16_from_bits(
        [UInt16(0xBDF7), UInt16(0xBE75), UInt16(0x3DE4)]
    )
    var kat_inv = List[Float32]([Float32(1), Float32(1), Float32(1)])
    var kat_dx = List[BFloat16](length=3, fill=BFloat16(0))
    var kat_dsc = List[Float32](length=1, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: BF16 forward retains fp32 inv_rms and feeds it directly into reverse.
    cpu_rms_norm_forward[DType.bfloat16](
        res,
        scale,
        norm,
        mean_sq,
        inv_rms,
        BatchWidth(1, 2),
        Float32(3.5),
        status,
    )
    cpu_rms_norm_backward[DType.bfloat16](
        res, scale, grad, inv_rms, dx_b, dsc_b, 1, 2, status
    )
    cpu_rms_norm_backward[DType.bfloat16](
        kat_res, kat_sc, kat_dy, kat_inv, kat_dx, kat_dsc, 3, 1, status
    )
    # Then: Statistics and scale gradients preserve full fp32 bits (not 0x3EF10000).
    assert_equal(status[0], Int32(0))
    assert_f32_bits(mean_sq, [UInt32(0x3F810100)])
    assert_f32_bits(inv_rms, [UInt32(0x3EF12628)])
    assert_f32_bits(dsc_b, [UInt32(0x3EF12628), UInt32(0)])
    assert_f32_bits(kat_dsc, [UInt32(0xBD052800)])


def test_should_compute_exact_rmsnorm_backward_when_fp32_and_bf16_execute() raises:
    # Given: Exact two-row RMSNorm backward inputs in both fp32 and bf16.
    var res_f = List[Float32]([Float32(3), Float32(4), Float32(0), Float32(2)])
    var sc_f = List[Float32]([Float32(2), Float32(0.5)])
    var dy_f = List[Float32]([Float32(1), Float32(2), Float32(3), Float32(4)])
    var inv = List[Float32]([Float32(0.25), Float32(0.5)])
    var dx_f = List[Float32](length=4, fill=Float32(0))
    var dsc_f = List[Float32](length=2, fill=Float32(0))
    var res_b = bf16_from_bits(
        [UInt16(0x4040), UInt16(0x4080), UInt16(0), UInt16(0x4000)]
    )
    var sc_b = bf16_from_bits([UInt16(0x4000), UInt16(0x3F00)])
    var dy_b = bf16_from_bits(
        [UInt16(0x3F80), UInt16(0x4000), UInt16(0x4040), UInt16(0x4080)]
    )
    var dx_b = List[BFloat16](length=4, fill=BFloat16(0))
    var dsc_b = List[Float32](length=2, fill=Float32(0))
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU RMSNorm backward runs both routes.
    cpu_rms_norm_backward[DType.float32](
        res_f, sc_f, dy_f, inv, dx_f, dsc_f, 2, 2, status
    )
    cpu_rms_norm_backward[DType.bfloat16](
        res_b, sc_b, dy_b, inv, dx_b, dsc_b, 2, 2, status
    )
    # Then: Only bf16 input gradients round; scale gradients stay exact fp32.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        dx_f,
        [
            UInt32(0x3E880000),
            UInt32(0xBD800000),
            UInt32(0x40400000),
            UInt32(0x3F000000),
        ],
    )
    assert_f32_bits(dsc_f, [UInt32(0x3F400000), UInt32(0x40C00000)])
    assert_bf16_bits(
        dx_b, [UInt16(0x3E88), UInt16(0xBD80), UInt16(0x4040), UInt16(0x3F00)]
    )
    assert_f32_bits(dsc_b, [UInt32(0x3F400000), UInt32(0x40C00000)])


def test_should_record_nonfinite_when_rmsnorm_forward_or_backward_overflows() raises:
    # Given: Root-argument overflow, late nonfinite scale, backward projection overflow,
    # nonfinite gradient, and zero-scale late scale-reduction overflow.
    var large_res = List[Float32]([Float32(1.5e19)])
    var one_f = List[Float32]([Float32(1)])
    var inv_one_f = List[Float32]([Float32(1)])
    var norm1 = List[Float32](length=1, fill=Float32(0))
    var ms1 = List[Float32](length=1, fill=Float32(0))
    var inv1 = List[Float32](length=1, fill=Float32(0))
    var st_root = List[Int32]([Int32(0)])
    var pair_res = List[Float32]([Float32(3), Float32(4)])
    var inf_scale = f32_from_bits([UInt32(0x3F800000), UInt32(0x7F800000)])
    var norm2 = List[Float32](length=2, fill=Float32(0))
    var st_scale = List[Int32]([Int32(0)])
    var big_res = List[Float32]([Float32(2.0e19)])
    var big_dy = List[Float32]([Float32(2.0e19)])
    var inf_dy = f32_from_bits([UInt32(0x7F800000)])
    var dx1 = List[Float32](length=1, fill=Float32(0))
    var dsc1 = List[Float32](length=1, fill=Float32(0))
    var st_proj = List[Int32]([Int32(0)])
    var st_inf = List[Int32]([Int32(0)])
    var two_big_res = List[Float32]([Float32(2.0e19), Float32(2.0e19)])
    var two_big_dy = List[Float32]([Float32(2.0e19), Float32(2.0e19)])
    var zero_sc = List[Float32]([Float32(0)])
    var two_one = List[Float32]([Float32(1), Float32(1)])
    var dx2 = List[Float32](length=2, fill=Float32(0))
    var st_late_dsc = List[Int32]([Int32(0)])
    # When: Each numerical overflow or nonfinite boundary runs.
    cpu_rms_norm_forward[DType.float32](
        large_res,
        one_f,
        norm1,
        ms1,
        inv1,
        BatchWidth(1, 1),
        Float32(2.0e38),
        st_root,
    )
    cpu_rms_norm_forward[DType.float32](
        pair_res,
        inf_scale,
        norm2,
        ms1,
        inv1,
        BatchWidth(1, 2),
        Float32(3.5),
        st_scale,
    )
    cpu_rms_norm_backward[DType.float32](
        big_res, one_f, big_dy, inv_one_f, dx1, dsc1, 1, 1, st_proj
    )
    cpu_rms_norm_backward[DType.float32](
        big_res, one_f, inf_dy, inv_one_f, dx1, dsc1, 1, 1, st_inf
    )
    cpu_rms_norm_backward[DType.float32](
        two_big_res, zero_sc, two_big_dy, two_one, dx2, dsc1, 2, 1, st_late_dsc
    )
    # Then: Every forward and reverse overflow/nonfinite stage sets STATUS_NON_FINITE.
    assert_equal(st_root[0], STATUS_NON_FINITE)
    assert_equal(st_scale[0], STATUS_NON_FINITE)
    assert_equal(st_proj[0], STATUS_NON_FINITE)
    assert_equal(st_inf[0], STATUS_NON_FINITE)
    assert_equal(st_late_dsc[0], STATUS_NON_FINITE)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
