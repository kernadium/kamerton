"""Numeric edge tests for shipping CPU residual, SiLU, and SwiGLU ops."""

from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.cpu_backend_ops import (
    cpu_residual_backward,
    cpu_swiglu_backward,
)
from kamerton_mojo.engine.cpu_forward_ops import (
    cpu_residual_forward,
    cpu_swiglu_forward,
)
from kamerton_mojo.engine.device_backend import STATUS_NON_FINITE
from kamerton_mojo.kernels.common_elementwise import _silu_value
from kamerton_mojo.kernels.core.cpu_dispatch import (
    dispatch_cpu_ranges,
    dispatch_cpu_work,
)
from tests.core.core_edge_test_support import (
    assert_bf16_bits,
    assert_f32_bits,
    bf16_from_bits,
    f32_from_bits,
)


def test_should_preserve_signed_zero_and_subnormals_when_residual_forward_runs() raises:
    # Given: All five signed-zero cancellation pairs, exact bf16 sums,
    # minimum subnormals, and negative-zero bf16 addition.
    var lhs_zero = f32_from_bits(
        [
            UInt32(0),
            UInt32(0),
            UInt32(0x80000000),
            UInt32(0x80000000),
            UInt32(0x3F800000),
        ]
    )
    var rhs_zero = f32_from_bits(
        [
            UInt32(0),
            UInt32(0x80000000),
            UInt32(0),
            UInt32(0x80000000),
            UInt32(0xBF800000),
        ]
    )
    var out_zero = List[Float32](length=5, fill=Float32(0))
    var lhs_b = bf16_from_bits([UInt16(0x3FC0), UInt16(0xBF80)])
    var rhs_b = bf16_from_bits([UInt16(0x3F00), UInt16(0x3E80)])
    var out_b = List[BFloat16](length=2, fill=BFloat16(0))
    var sub_f = f32_from_bits([UInt32(1)])
    var zero_f = List[Float32]([Float32(0)])
    var out_sub_f = List[Float32](length=1, fill=Float32(0))
    var sub_b = bf16_from_bits([UInt16(1), UInt16(0x8000)])
    var rhs_sub_b = bf16_from_bits([UInt16(0), UInt16(0x8000)])
    var out_sub_b = List[BFloat16](length=2, fill=BFloat16(0))
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU residual forward evaluates every edge pair.
    cpu_residual_forward[DType.float32](lhs_zero, rhs_zero, out_zero, 5, status)
    cpu_residual_forward[DType.bfloat16](lhs_b, rhs_b, out_b, 2, status)
    cpu_residual_forward[DType.float32](sub_f, zero_f, out_sub_f, 1, status)
    cpu_residual_forward[DType.bfloat16](sub_b, rhs_sub_b, out_sub_b, 2, status)
    # Then: Only -0 + -0 keeps negative zero, exact bf16 sums hold, subnormals survive.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        out_zero,
        [UInt32(0), UInt32(0), UInt32(0), UInt32(0x80000000), UInt32(0)],
    )
    assert_bf16_bits(out_b, [UInt16(0x4000), UInt16(0xBF40)])
    assert_f32_bits(out_sub_f, [UInt32(1)])
    assert_bf16_bits(out_sub_b, [UInt16(1), UInt16(0x8000)])


def test_should_preserve_bits_and_refuse_overflow_when_residual_ops_execute() raises:
    # Given: Signed subnormals/zeros for residual backward plus late inf and overflow.
    var grad_f = f32_from_bits(
        [UInt32(0x80000000), UInt32(0x00000001), UInt32(0x80000001)]
    )
    var byp_f = List[Float32](length=3, fill=Float32(0))
    var dwn_f = List[Float32](length=3, fill=Float32(0))
    var grad_b = bf16_from_bits(
        [UInt16(0x8000), UInt16(0x0001), UInt16(0x3F80), UInt16(0xBF80)]
    )
    var byp_b = List[BFloat16](length=4, fill=BFloat16(0))
    var dwn_b = List[BFloat16](length=4, fill=BFloat16(0))
    var st_ok = List[Int32]([Int32(0)])
    var max_lhs = f32_from_bits([UInt32(0x7F7FFFFF)])
    var max_rhs = f32_from_bits([UInt32(0x7F7FFFFF)])
    var ov_out = List[Float32](length=1, fill=Float32(0))
    var st_ov = List[Int32]([Int32(0)])
    var late_inf = f32_from_bits([UInt32(0x3F800000), UInt32(0x7F800000)])
    var two_f = List[Float32]([Float32(1), Float32(2)])
    var inf_out = List[Float32](length=2, fill=Float32(0))
    var st_fwd_inf = List[Int32]([Int32(0)])
    var st_bwd_inf = List[Int32]([Int32(0)])
    var b_out = List[Float32](length=2, fill=Float32(0))
    var d_out = List[Float32](length=2, fill=Float32(0))
    # When: Residual forward/backward run on edge and overflow/nonfinite inputs.
    cpu_residual_backward[DType.float32](grad_f, byp_f, dwn_f, 3, st_ok)
    cpu_residual_backward[DType.bfloat16](grad_b, byp_b, dwn_b, 4, st_ok)
    cpu_residual_forward[DType.float32](max_lhs, max_rhs, ov_out, 1, st_ov)
    cpu_residual_forward[DType.float32](two_f, late_inf, inf_out, 2, st_fwd_inf)
    cpu_residual_backward[DType.float32](late_inf, b_out, d_out, 2, st_bwd_inf)
    # Then: Finite edge codes copy bit-exactly; overflow and late inf set non-finite.
    assert_equal(st_ok[0], Int32(0))
    assert_f32_bits(
        byp_f, [UInt32(0x80000000), UInt32(0x00000001), UInt32(0x80000001)]
    )
    assert_f32_bits(
        dwn_f, [UInt32(0x80000000), UInt32(0x00000001), UInt32(0x80000001)]
    )
    assert_bf16_bits(
        byp_b, [UInt16(0x8000), UInt16(0x0001), UInt16(0x3F80), UInt16(0xBF80)]
    )
    assert_bf16_bits(
        dwn_b, [UInt16(0x8000), UInt16(0x0001), UInt16(0x3F80), UInt16(0xBF80)]
    )
    assert_equal(st_ov[0], STATUS_NON_FINITE)
    assert_equal(st_fwd_inf[0], STATUS_NON_FINITE)
    assert_equal(st_bwd_inf[0], STATUS_NON_FINITE)


def test_should_preserve_silu_branch_stability_and_subnormals_when_swiglu_runs_with_unit_up() raises:
    # Given: Unit up-projections isolating exact SiLU forward/backward edges:
    # signed zeros, large magnitudes (-100, 100), nonzero derivatives, and subnormals.
    var up4 = List[Float32](length=4, fill=Float32(1))
    var gate_std = f32_from_bits(
        [UInt32(0xBF800000), UInt32(0x80000000), UInt32(0), UInt32(0x3F800000)]
    )
    var out_std = List[Float32](length=4, fill=Float32(0))
    var gate_big = f32_from_bits(
        [UInt32(0xC2C80000), UInt32(0x80000000), UInt32(0), UInt32(0x42C80000)]
    )
    var out_big = List[Float32](length=4, fill=Float32(0))
    var gate_drv = List[Float32](
        [Float32(-1), Float32(0), Float32(1), Float32(2)]
    )
    var dy_drv = List[Float32]([Float32(1), Float32(2), Float32(3), Float32(4)])
    var dup_drv = List[Float32](length=4, fill=Float32(0))
    var dgt_drv = List[Float32](length=4, fill=Float32(0))
    var up2 = List[Float32](length=2, fill=Float32(1))
    var dy2 = List[Float32](length=2, fill=Float32(1))
    var gate_ext = List[Float32]([Float32(-100), Float32(100)])
    var dup_ext = List[Float32](length=2, fill=Float32(0))
    var dgt_ext = List[Float32](length=2, fill=Float32(0))
    var up1_f = List[Float32]([Float32(1)])
    var sub_gt_f = f32_from_bits([UInt32(0x00800000)])
    var sub_out_f = List[Float32](length=1, fill=Float32(0))
    var up3_b = bf16_from_bits([UInt16(0x3F80), UInt16(0x3F80), UInt16(0x3F80)])
    var gt3_b = bf16_from_bits([UInt16(0xBF80), UInt16(0), UInt16(0x3F80)])
    var out3_b = List[BFloat16](length=3, fill=BFloat16(0))
    var up1_b = bf16_from_bits([UInt16(0x3F80)])
    var sub_gt_b = bf16_from_bits([UInt16(0x0080)])
    var sub_out_b = List[BFloat16](length=1, fill=BFloat16(0))
    var status = List[Int32]([Int32(0)])
    # When: Shipping CPU SwiGLU forward and backward run with up = 1.
    cpu_swiglu_forward[DType.float32](up4, gate_std, out_std, 4, status)
    cpu_swiglu_forward[DType.float32](up4, gate_big, out_big, 4, status)
    cpu_swiglu_backward[DType.float32](
        up4, gate_drv, dy_drv, dup_drv, dgt_drv, 4, status
    )
    cpu_swiglu_backward[DType.float32](
        up2, gate_ext, dy2, dup_ext, dgt_ext, 2, status
    )
    cpu_swiglu_forward[DType.float32](up1_f, sub_gt_f, sub_out_f, 1, status)
    cpu_swiglu_forward[DType.bfloat16](up3_b, gt3_b, out3_b, 3, status)
    cpu_swiglu_forward[DType.bfloat16](up1_b, sub_gt_b, sub_out_b, 1, status)
    # Then: Exact IEEE-754 SiLU values, derivatives, signed zeros, and subnormals hold.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        out_std,
        [UInt32(0xBE89B2B1), UInt32(0x80000000), UInt32(0), UInt32(0x3F3B26A8)],
    )
    assert_f32_bits(
        out_big,
        [UInt32(0x80000A8C), UInt32(0x80000000), UInt32(0), UInt32(0x42C80000)],
    )
    assert_f32_bits(
        dgt_drv,
        [
            UInt32(0x3D94217C),
            UInt32(0x3F800000),
            UInt32(0x40321CDD),
            UInt32(0x408B9ED2),
        ],
    )
    assert_f32_bits(dgt_ext, [UInt32(0x80000A71), UInt32(0x3F800000)])
    assert_f32_bits(sub_out_f, [UInt32(0x00400000)])
    assert_bf16_bits(out3_b, [UInt16(0xBE8A), UInt16(0), UInt16(0x3F3B)])
    assert_bf16_bits(sub_out_b, [UInt16(0x0040)])


def test_should_preserve_subnormals_when_parallel_cpu_dispatch_executes() raises:
    # Given: 32 copies of -100.0 whose exact SiLU value is negative subnormal 0x80000A8C.
    var count = 32
    var inputs = List[Float32](length=count, fill=Float32(-100.0))
    var ones = List[Float32](length=count, fill=Float32(1.0))
    var swiglu_out = List[Float32](length=count, fill=Float32(0))
    var work_out = List[UInt32](length=count, fill=UInt32(0))
    var range_out = List[UInt32](length=count, fill=UInt32(0))
    var in_ptr = inputs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var work_ptr = work_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var range_ptr = range_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var status = List[Int32]([Int32(0)])

    def eval_work(item: Int) {imm in_ptr, imm work_ptr}:
        work_ptr.unsafe_offset(item)[] = bitcast[DType.uint32](
            _silu_value(in_ptr.unsafe_offset(item)[])
        )

    def eval_range(
        _task: Int, start: Int, end: Int
    ) {imm in_ptr, imm range_ptr}:
        for idx in range(start, end):
            range_ptr.unsafe_offset(idx)[] = bitcast[DType.uint32](
                _silu_value(in_ptr.unsafe_offset(idx)[])
            )

    # When: dispatch_cpu_work, dispatch_cpu_ranges, and cpu_swiglu_forward run in parallel.
    dispatch_cpu_work(eval_work, count)
    _ = dispatch_cpu_ranges(eval_range, count)
    cpu_swiglu_forward[DType.float32](ones, inputs, swiglu_out, count, status)
    # Then: Clearing worker MXCSR FTZ/DAZ preserves 0x80000A8C on every thread.
    assert_equal(status[0], Int32(0))
    for idx in range(count):
        assert_equal(work_out[idx], UInt32(0x80000A8C))
        assert_equal(range_out[idx], UInt32(0x80000A8C))
        assert_equal(bitcast[DType.uint32](swiglu_out[idx]), UInt32(0x80000A8C))


def test_should_round_compound_swiglu_once_and_preserve_subnormals_when_both_routes_run() raises:
    # Given: Exact fp32 signed-zero raw-gate cases, bf16 single-store forward & backward
    # discriminators (0xBE5D vs staged 0xBE5C; 0x3E88/0xBF44), and subnormal products.
    var up_f = List[Float32]([Float32(2), Float32(3), Float32(4), Float32(5)])
    var gt_f = List[Float32](
        [Float32(0), Float32(1000), Float32(-1000), Float32(0)]
    )
    var out_f = List[Float32](length=4, fill=Float32(0))
    var sz_up = List[Float32]([Float32(2), Float32(-3)])
    var sz_gt = f32_from_bits([UInt32(0), UInt32(0x80000000)])
    var sz_out = List[Float32](length=2, fill=Float32(0))
    var bf_up = bf16_from_bits([UInt16(0x4040)])
    var bf_gt = bf16_from_bits([UInt16(0xC080)])
    var bf_out = List[BFloat16](length=1, fill=BFloat16(0))
    var bwd_up = bf16_from_bits([UInt16(0xC07C)])
    var bwd_gt = bf16_from_bits([UInt16(0xC080)])
    var bwd_dy = bf16_from_bits([UInt16(0xC06C)])
    var bwd_dup = List[BFloat16](length=1, fill=BFloat16(0))
    var bwd_dgt = List[BFloat16](length=1, fill=BFloat16(0))
    var sub_up_f = f32_from_bits([UInt32(0x00800000)])
    var sub_gt_f = f32_from_bits([UInt32(0x00800000)])
    var half_f = List[Float32]([Float32(0.5)])
    var sub_fwd_f = List[Float32](length=1, fill=Float32(0))
    var sub_dup_f = List[Float32](length=1, fill=Float32(0))
    var sub_dgt_f = List[Float32](length=1, fill=Float32(0))
    var sub_up_b = bf16_from_bits([UInt16(0x0080)])
    var sub_gt_b = bf16_from_bits([UInt16(0x0080)])
    var half_b = bf16_from_bits([UInt16(0x3F00)])
    var sub_fwd_b = List[BFloat16](length=1, fill=BFloat16(0))
    var sub_dup_b = List[BFloat16](length=1, fill=BFloat16(0))
    var sub_dgt_b = List[BFloat16](length=1, fill=BFloat16(0))
    var status = List[Int32]([Int32(0)])
    # When: Compound SwiGLU forward and backward run on fp32 and bf16.
    cpu_swiglu_forward[DType.float32](up_f, gt_f, out_f, 4, status)
    cpu_swiglu_forward[DType.float32](sz_up, sz_gt, sz_out, 2, status)
    cpu_swiglu_forward[DType.bfloat16](bf_up, bf_gt, bf_out, 1, status)
    cpu_swiglu_backward[DType.bfloat16](
        bwd_up, bwd_gt, bwd_dy, bwd_dup, bwd_dgt, 1, status
    )
    cpu_swiglu_forward[DType.float32](sub_up_f, half_f, sub_fwd_f, 1, status)
    cpu_swiglu_forward[DType.bfloat16](sub_up_b, half_b, sub_fwd_b, 1, status)
    cpu_swiglu_backward[DType.float32](
        sub_up_f, sub_gt_f, half_f, sub_dup_f, sub_dgt_f, 1, status
    )
    cpu_swiglu_backward[DType.bfloat16](
        sub_up_b, sub_gt_b, half_b, sub_dup_b, sub_dgt_b, 1, status
    )
    # Then: Single-store compound codes and subnormal products match bit-for-bit.
    assert_equal(status[0], Int32(0))
    assert_f32_bits(
        out_f, [UInt32(0), UInt32(0x453B8000), UInt32(0x80000000), UInt32(0)]
    )
    assert_f32_bits(sz_out, [UInt32(0), UInt32(0)])
    assert_bf16_bits(bf_out, [UInt16(0xBE5D)])
    assert_bf16_bits(bwd_dup, [UInt16(0x3E88)])
    assert_bf16_bits(bwd_dgt, [UInt16(0xBF44)])
    assert_f32_bits(sub_fwd_f, [UInt32(0x0027D660)])
    assert_bf16_bits(sub_fwd_b, [UInt16(0x0028)])
    assert_f32_bits(sub_dup_f, [UInt32(0x00200000)])
    assert_f32_bits(sub_dgt_f, [UInt32(0x00200000)])
    assert_bf16_bits(sub_dup_b, [UInt16(0x0020)])
    assert_bf16_bits(sub_dgt_b, [UInt16(0x0020)])


def test_should_record_nonfinite_when_swiglu_forward_or_second_backward_output_overflows() raises:
    # Given: Nonfinite operands, forward product overflow, and backward late
    # second-product overflow (d_up = 0 is finite while d_gate overflows).
    var max_f = f32_from_bits([UInt32(0x7F7FFFFF)])
    var inf_f = f32_from_bits([UInt32(0x7F800000)])
    var one_f = List[Float32]([Float32(1)])
    var two_f = List[Float32]([Float32(2)])
    var zero_f = List[Float32]([Float32(0)])
    var out_f = List[Float32](length=1, fill=Float32(0))
    var dup_f = List[Float32](length=1, fill=Float32(0))
    var dgt_f = List[Float32](length=1, fill=Float32(0))
    var st_fwd_inf = List[Int32]([Int32(0)])
    var st_fwd_ov = List[Int32]([Int32(0)])
    var st_bwd_inf = List[Int32]([Int32(0)])
    var st_bwd_ov = List[Int32]([Int32(0)])
    var st_silu_ov = List[Int32]([Int32(0)])
    # When: Each nonfinite or overflow boundary runs.
    cpu_swiglu_forward[DType.float32](inf_f, one_f, out_f, 1, st_fwd_inf)
    cpu_swiglu_forward[DType.float32](max_f, two_f, out_f, 1, st_fwd_ov)
    cpu_swiglu_backward[DType.float32](
        two_f, one_f, inf_f, dup_f, dgt_f, 1, st_bwd_inf
    )
    cpu_swiglu_backward[DType.float32](
        max_f, zero_f, two_f, dup_f, dgt_f, 1, st_bwd_ov
    )
    cpu_swiglu_backward[DType.float32](
        one_f, two_f, max_f, dup_f, dgt_f, 1, st_silu_ov
    )
    # Then: Every stage sets STATUS_NON_FINITE, including late second-output overflow.
    assert_equal(st_fwd_inf[0], STATUS_NON_FINITE)
    assert_equal(st_fwd_ov[0], STATUS_NON_FINITE)
    assert_equal(st_bwd_inf[0], STATUS_NON_FINITE)
    assert_equal(st_bwd_ov[0], STATUS_NON_FINITE)
    assert_equal(st_silu_ov[0], STATUS_NON_FINITE)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
