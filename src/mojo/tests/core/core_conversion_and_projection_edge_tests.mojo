"""Numeric edge tests for shipping CPU dtype conversion, matmul, and dense ops."""

from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.cpu_backend_ops import cpu_output_bias_backward
from kamerton_mojo.engine.cpu_forward_ops import (
    cpu_prepare_compute,
    cpu_project_backward,
    cpu_project_biased,
    cpu_project_unbiased,
)
from kamerton_mojo.engine.device_backend import (
    ProjectionShape,
    STATUS_NON_FINITE,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    round_fp32_to_bf16_bits,
)
from tests.core.core_edge_test_support import (
    assert_bf16_bits,
    assert_f32_bits,
    bf16_from_bits,
    cpu_test_workspace,
    f32_from_bits,
)


def test_should_round_to_nearest_even_when_fp32_converts_to_bfloat16() raises:
    # Given: Values below a tie, on even and odd midpoints, and above a midpoint.
    var src = f32_from_bits(
        [
            UInt32(0x3F807FFF),
            UInt32(0x3F808000),
            UInt32(0x3F818000),
            UInt32(0x3F808001),
            UInt32(0xBF818000),
        ]
    )
    var dst = List[BFloat16](length=5, fill=BFloat16(0))
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU compute preparation rounds once to bfloat16 via RNE.
    cpu_prepare_compute[DType.bfloat16](src, dst, status)
    # Then: Every tie selects the exact even bfloat16 code and stays finite.
    assert_equal(status[0], Int32(0))
    assert_bf16_bits(
        dst,
        [
            UInt16(0x3F80),
            UInt16(0x3F80),
            UInt16(0x3F82),
            UInt16(0x3F81),
            UInt16(0xBF82),
        ],
    )


def test_should_preserve_subnormals_and_signed_zeros_when_preparing_compute_buffers() raises:
    # Given: Minimum subnormals and both signed zeros for fp32 and bf16 routes.
    var fp32_src = f32_from_bits([UInt32(1), UInt32(0), UInt32(0x80000000)])
    var bf16_src = f32_from_bits(
        [UInt32(0x00008001), UInt32(0), UInt32(0x80000000)]
    )
    var fp32_dst = List[Float32](length=3, fill=Float32(0))
    var bf16_dst = List[BFloat16](length=3, fill=BFloat16(0))
    var status = List[Int32]([Int32(0)])
    # When: Both storage-route preparations execute through finite boundaries.
    cpu_prepare_compute[DType.float32](fp32_src, fp32_dst, status)
    cpu_prepare_compute[DType.bfloat16](bf16_src, bf16_dst, status)
    # Then: Neither route flushes subnormals or canonicalizes negative zero.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(fp32_dst, [UInt32(1), UInt32(0), UInt32(0x80000000)])
    assert_bf16_bits(bf16_dst, [UInt16(1), UInt16(0), UInt16(0x8000)])
    assert_equal(
        round_fp32_to_bf16_bits(bitcast[DType.float32](UInt32(0x00010000))),
        UInt16(1),
    )


def test_should_round_rne_and_refuse_late_overflow_when_prepare_runs_in_parallel() raises:
    # Given: 512-element multi-core buffers with RNE ties, subnormals, signed zero,
    # plus a copy whose final element overflows bf16 or carries qNaN.
    var count = 512
    var src = List[Float32](capacity=count)
    var expected = List[UInt16](capacity=count)
    var patterns: List[UInt32] = [
        UInt32(0x3F808000),
        UInt32(0x3F818000),
        UInt32(0x00008001),
        UInt32(0x80000000),
        UInt32(0x3F808001),
        UInt32(0xBF818000),
    ]
    var expect_pat: List[UInt16] = [
        UInt16(0x3F80),
        UInt16(0x3F82),
        UInt16(0x0001),
        UInt16(0x8000),
        UInt16(0x3F81),
        UInt16(0xBF82),
    ]
    for idx in range(count):
        var slot = idx % 6
        src.append(bitcast[DType.float32](patterns[slot]))
        expected.append(expect_pat[slot])
    var overflow_src = src.copy()
    overflow_src[count - 1] = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var nan_src = src.copy()
    nan_src[count - 1] = bitcast[DType.float32](UInt32(0x7FC00001))
    var dst = List[BFloat16](length=count, fill=BFloat16(0))
    var dst_ov = List[BFloat16](length=count, fill=BFloat16(0))
    var dst_nan = List[Float32](length=count, fill=Float32(0))
    var st_ok = List[Int32]([Int32(0)])
    var st_ov = List[Int32]([Int32(0)])
    var st_nan = List[Int32]([Int32(0)])
    # When: Parallel preparation executes across physical CPU cores.
    cpu_prepare_compute[DType.bfloat16](src, dst, st_ok)
    cpu_prepare_compute[DType.bfloat16](overflow_src, dst_ov, st_ov)
    cpu_prepare_compute[DType.float32](nan_src, dst_nan, st_nan)
    # Then: Finite ties match bit-for-bit; late overflow and NaN set non-finite.
    assert_equal(st_ok[0], Int32(0))
    assert_bf16_bits(dst, expected)
    assert_equal(st_ov[0], STATUS_NON_FINITE)
    assert_equal(st_nan[0], STATUS_NON_FINITE)


def test_should_round_once_when_bfloat16_projection_and_dense_bias_execute() raises:
    # Given: Exact bf16 projection, accumulation discriminator, midpoint ties,
    # and a single-store bias discriminator rejecting staged bf16 rounding.
    var work = cpu_test_workspace[DType.bfloat16]()
    var status = List[Int32]([Int32(0)])
    var disc_in = bf16_from_bits(
        [UInt16(0xBDF7), UInt16(0xBE75), UInt16(0x3DE4)]
    )
    var disc_wt = bf16_from_bits(
        [UInt16(0x4014), UInt16(0xBFB7), UInt16(0xBF5C)]
    )
    var disc_out = List[BFloat16](length=1, fill=BFloat16(0))
    var mid_in = bf16_from_bits(
        [UInt16(0x3F80), UInt16(0x3B80), UInt16(0x3F81), UInt16(0x3B80)]
    )
    var mid_wt = bf16_from_bits([UInt16(0x3F80), UInt16(0x3F80)])
    var mid_out = List[BFloat16](length=2, fill=BFloat16(0))
    var bias_in = bf16_from_bits([UInt16(0x3E07)])
    var bias_wt = bf16_from_bits([UInt16(0x3E4D)])
    var bias_vec = bf16_from_bits([UInt16(0x3E8F)])
    var bias_out = List[BFloat16](length=1, fill=BFloat16(0))
    # When: Shipping unbiased and biased CPU projections run in fp32 accumulation.
    cpu_project_unbiased[DType.bfloat16](
        work, disc_in, disc_wt, disc_out, ProjectionShape(1, 3, 1), status
    )
    cpu_project_unbiased[DType.bfloat16](
        work, mid_in, mid_wt, mid_out, ProjectionShape(2, 2, 1), status
    )
    cpu_project_biased[DType.bfloat16](
        work,
        bias_in,
        bias_wt,
        bias_vec,
        bias_out,
        ProjectionShape(1, 1, 1),
        status,
    )
    # Then: Exact RNE codes distinguish single-store accumulation from staged rounding.
    assert_equal(status[0], Int32(0))
    assert_bf16_bits(disc_out, [UInt16(0xBD05)])
    assert_bf16_bits(mid_out, [UInt16(0x3F80), UInt16(0x3F82)])
    assert_bf16_bits(bias_out, [UInt16(0x3E9D)])


def test_should_keep_fp32_parameter_gradients_when_bf16_projection_reverses() raises:
    # Given: Exact fp32 dense-forward/backward and bf16 mixed-store reverse KATs.
    var work_f = cpu_test_workspace[DType.float32]()
    var work_b = cpu_test_workspace[DType.bfloat16]()
    var status = List[Int32]([Int32(0)])
    var in_f = List[Float32]([Float32(1), Float32(2), Float32(3), Float32(4)])
    var wt_f = List[Float32](
        [Float32(1), Float32(2), Float32(3), Float32(4), Float32(5), Float32(6)]
    )
    var bi_f = List[Float32]([Float32(0.5), Float32(-1), Float32(2)])
    var out_f = List[Float32](length=6, fill=Float32(0))
    var in_b = bf16_from_bits([UInt16(0x4014), UInt16(0xBFB7), UInt16(0xBF5C)])
    var wt_b = bf16_from_bits([UInt16(0x3F80)])
    var dy_b = bf16_from_bits([UInt16(0xBDF7), UInt16(0xBE75), UInt16(0x3DE4)])
    var dx_b = List[BFloat16](length=3, fill=BFloat16(0))
    var dw_b = List[Float32](length=1, fill=Float32(0))
    var db_b = List[Float32](length=1, fill=Float32(0))
    # When: Biased fp32 forward and bf16 projection + bias backward execute.
    cpu_project_biased[DType.float32](
        work_f, in_f, wt_f, bi_f, out_f, ProjectionShape(2, 2, 3), status
    )
    cpu_project_backward[DType.bfloat16](
        work_b, in_b, wt_b, dy_b, dx_b, dw_b, ProjectionShape(3, 1, 1), status
    )
    cpu_output_bias_backward[DType.bfloat16](dy_b, db_b, 3, 1, status)
    # Then: Forward broadcast is exact; bf16 reverse rounds only dx while dw/db stay fp32.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        out_f,
        [
            UInt32(0x40B00000),
            UInt32(0x41200000),
            UInt32(0x41980000),
            UInt32(0x41380000),
            UInt32(0x41C00000),
            UInt32(0x42240000),
        ],
    )
    assert_bf16_bits(dx_b, [UInt16(0xBDF7), UInt16(0xBE75), UInt16(0x3DE4)])
    assert_f32_bits(dw_b, [UInt32(0xBD052800)])
    assert_f32_bits(db_b, [UInt32(0xBE7E8000)])


def test_should_match_disclosed_ftz_on_matmul_and_preserve_bias_subnormal_when_cpu_runs() raises:
    # Given: Minimum subnormal operands for MAX CPU matmul vs scalar bias backward.
    var work_f = cpu_test_workspace[DType.float32]()
    var work_b = cpu_test_workspace[DType.bfloat16]()
    var status = List[Int32]([Int32(0)])
    var sub_f = f32_from_bits([UInt32(1)])
    var one_f = List[Float32]([Float32(1)])
    var zero_f = List[Float32]([Float32(0)])
    var sub_b = bf16_from_bits([UInt16(1)])
    var one_b = bf16_from_bits([UInt16(0x3F80)])
    var zero_b = bf16_from_bits([UInt16(0)])
    var mm_f = List[Float32](length=1, fill=Float32(0))
    var mm_b = List[BFloat16](length=1, fill=BFloat16(0))
    var dense_one_f = List[Float32](length=1, fill=Float32(0))
    var dense_one_b = List[BFloat16](length=1, fill=BFloat16(0))
    var db_f = List[Float32](length=1, fill=Float32(0))
    var db_b = List[Float32](length=1, fill=Float32(0))
    # When: Disclosed MAX CPU matmul and non-matmul bias reduction run.
    cpu_project_biased[DType.float32](
        work_f, sub_f, one_f, zero_f, mm_f, ProjectionShape(1, 1, 1), status
    )
    cpu_project_biased[DType.bfloat16](
        work_b, sub_b, one_b, zero_b, mm_b, ProjectionShape(1, 1, 1), status
    )
    cpu_project_biased[DType.float32](
        work_f,
        sub_f,
        one_f,
        one_f,
        dense_one_f,
        ProjectionShape(1, 1, 1),
        status,
    )
    cpu_project_biased[DType.bfloat16](
        work_b,
        sub_b,
        one_b,
        one_b,
        dense_one_b,
        ProjectionShape(1, 1, 1),
        status,
    )
    cpu_output_bias_backward[DType.float32](sub_f, db_f, 1, 1, status)
    cpu_output_bias_backward[DType.bfloat16](sub_b, db_b, 1, 1, status)
    # Then: MAX CPU matmul flushes subnormal products under NUMERICS-001,
    # while bias-add normal values and scalar bias reduction preserve exact bits.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(mm_f, [UInt32(0)])
    assert_bf16_bits(mm_b, [UInt16(0)])
    assert_f32_bits(dense_one_f, [UInt32(0x3F800000)])
    assert_bf16_bits(dense_one_b, [UInt16(0x3F80)])
    assert_f32_bits(db_f, [UInt32(1)])
    assert_f32_bits(db_b, [UInt32(0x00010000)])


def test_should_record_nonfinite_when_projection_or_bias_overflows_or_has_inf() raises:
    # Given: Finite operands overflowing fp32/bf16 matmul, bias add, bias reduction,
    # and a late nonfinite input in projection backward.
    var work_f = cpu_test_workspace[DType.float32]()
    var work_b = cpu_test_workspace[DType.bfloat16]()
    var max_f = f32_from_bits([UInt32(0x7F7FFFFF)])
    var two_f = List[Float32]([Float32(2)])
    var one_f = List[Float32]([Float32(1)])
    var max_b = bf16_from_bits([UInt16(0x7F7F)])
    var two_b = bf16_from_bits([UInt16(0x4000)])
    var out_f = List[Float32](length=1, fill=Float32(0))
    var out_b = List[BFloat16](length=1, fill=BFloat16(0))
    var st_mm_f = List[Int32]([Int32(0)])
    var st_mm_b = List[Int32]([Int32(0)])
    var st_bias_ov = List[Int32]([Int32(0)])
    var st_bias_inf = List[Int32]([Int32(0)])
    var st_bwd_inf = List[Int32]([Int32(0)])
    var st_db_ov = List[Int32]([Int32(0)])
    var inf_f = f32_from_bits([UInt32(0x7F800000)])
    var zero_wt = List[Float32]([Float32(0)])
    var zero_dy = List[Float32]([Float32(0)])
    var dx_f = List[Float32](length=1, fill=Float32(0))
    var dw_f = List[Float32](length=1, fill=Float32(0))
    var two_max_f = f32_from_bits([UInt32(0x7F7FFFFF), UInt32(0x7F7FFFFF)])
    var db_f = List[Float32](length=1, fill=Float32(0))
    # When: Each finite overflow or nonfinite operand runs through shipping ops.
    cpu_project_unbiased[DType.float32](
        work_f, max_f, two_f, out_f, ProjectionShape(1, 1, 1), st_mm_f
    )
    cpu_project_unbiased[DType.bfloat16](
        work_b, max_b, two_b, out_b, ProjectionShape(1, 1, 1), st_mm_b
    )
    cpu_project_biased[DType.float32](
        work_f, one_f, max_f, max_f, out_f, ProjectionShape(1, 1, 1), st_bias_ov
    )
    cpu_project_biased[DType.float32](
        work_f,
        one_f,
        one_f,
        inf_f,
        out_f,
        ProjectionShape(1, 1, 1),
        st_bias_inf,
    )
    cpu_project_backward[DType.float32](
        work_f,
        inf_f,
        zero_wt,
        zero_dy,
        dx_f,
        dw_f,
        ProjectionShape(1, 1, 1),
        st_bwd_inf,
    )
    cpu_output_bias_backward[DType.float32](two_max_f, db_f, 2, 1, st_db_ov)
    # Then: Every overflow and late nonfinite boundary records STATUS_NON_FINITE.
    assert_equal(st_mm_f[0], STATUS_NON_FINITE)
    assert_equal(st_mm_b[0], STATUS_NON_FINITE)
    assert_equal(st_bias_ov[0], STATUS_NON_FINITE)
    assert_equal(st_bias_inf[0], STATUS_NON_FINITE)
    assert_equal(st_bwd_inf[0], STATUS_NON_FINITE)
    assert_equal(st_db_ov[0], STATUS_NON_FINITE)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
