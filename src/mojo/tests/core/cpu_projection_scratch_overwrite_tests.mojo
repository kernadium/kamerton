"""Pre-filled-buffer overwrite controls for CPU native-storage projections."""

from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from kamerton_mojo.kernels.native_cpu_matrix_storage import (
    execute_cpu_projection_into,
)


def _deterministic_operand[
    dtype: DType
](count: Int, stride: Int, offset: Int, modulus: Int) -> List[Scalar[dtype]]:
    var values = List[Scalar[dtype]](capacity=count)
    var half = modulus // 2
    for idx in range(count):
        var raw = Float32(((idx * stride + offset) % modulus) - half)
        values.append((raw * Float32(0.0625)).cast[dtype]())
    return values^


def _poison_sentinels() -> List[Tuple[UInt32, Float32]]:
    var sentinels = List[Tuple[UInt32, Float32]](capacity=3)
    var qnan_bits = UInt32(0x7FC01234)
    var pos_inf_bits = UInt32(0x7F800000)
    var finite_bits = bitcast[DType.uint32](Float32(98765.25))
    sentinels.append((qnan_bits, bitcast[DType.float32](qnan_bits)))
    sentinels.append((pos_inf_bits, bitcast[DType.float32](pos_inf_bits)))
    sentinels.append((finite_bits, Float32(123.5)))
    return sentinels^


def _test_shapes() -> List[Tuple[Int, Int, Int]]:
    var shapes = List[Tuple[Int, Int, Int]](capacity=8)
    shapes.append((1, 1, 1))
    shapes.append((1, 7, 1))
    shapes.append((1, 32, 64))
    shapes.append((3, 5, 7))
    shapes.append((13, 17, 19))
    shapes.append((17, 33, 1))
    shapes.append((33, 65, 17))
    shapes.append((64, 32, 48))
    return shapes^


def _assert_same_bits[
    dtype: DType
](actual: List[Scalar[dtype]], expected: List[Scalar[dtype]]) raises:
    assert_equal(len(actual), len(expected))
    for idx in range(len(actual)):
        comptime if dtype == DType.bfloat16:
            assert_equal(
                bitcast[DType.uint16](actual[idx]),
                bitcast[DType.uint16](expected[idx]),
            )
        else:
            assert_equal(
                bitcast[DType.uint32](actual[idx]),
                bitcast[DType.uint32](expected[idx]),
            )


def _run_projection[
    in_dtype: DType,
    out_dtype: DType,
    transpose_b: Bool,
    with_bias: Bool,
](
    left: List[Scalar[in_dtype]],
    right: List[Scalar[in_dtype]],
    bias: List[Scalar[in_dtype]],
    mut output: List[Scalar[out_dtype]],
    mut scratch: List[Float32],
    rows: Int,
    inner: Int,
    columns: Int,
) raises:
    try:
        execute_cpu_projection_into[
            in_dtype, out_dtype, transpose_b, with_bias
        ](left, right, bias, output, scratch, rows, inner, columns)
    except error:
        raise Error("cpu_projection_failed:" + error.identifier())


def _verify_poisoned_case[
    in_dtype: DType,
    out_dtype: DType,
    transpose_b: Bool,
    with_bias: Bool,
](
    rows: Int,
    inner: Int,
    columns: Int,
    poison_f32_bits: UInt32,
    poison_out_f32: Float32,
) raises:
    var out_count = rows * columns
    var left = _deterministic_operand[in_dtype](rows * inner, 7, 3, 19)
    var right_count = (columns * inner) if transpose_b else (inner * columns)
    var right = _deterministic_operand[in_dtype](right_count, 11, 5, 17)
    var bias_count = columns if with_bias else 1
    var bias = _deterministic_operand[in_dtype](bias_count, 3, 1, 11)

    var scratch_zero = List[Float32](length=out_count, fill=Float32(0))
    var out_zero = List[Scalar[out_dtype]](
        length=out_count, fill=Scalar[out_dtype](0)
    )
    _run_projection[in_dtype, out_dtype, transpose_b, with_bias](
        left, right, bias, out_zero, scratch_zero, rows, inner, columns
    )

    var poison_f32 = bitcast[DType.float32](poison_f32_bits)
    var scratch_poison = List[Float32](length=out_count, fill=poison_f32)
    var out_poison = List[Scalar[out_dtype]](
        length=out_count, fill=poison_out_f32.cast[out_dtype]()
    )
    _run_projection[in_dtype, out_dtype, transpose_b, with_bias](
        left, right, bias, out_poison, scratch_poison, rows, inner, columns
    )

    _assert_same_bits[out_dtype](out_poison, out_zero)

    var untouched = 0
    for idx in range(out_count):
        if bitcast[DType.uint32](scratch_poison[idx]) == poison_f32_bits:
            untouched += 1
    if columns == 1:
        assert_true(untouched == 0 or untouched == out_count)
    else:
        assert_equal(untouched, 0)


def _verify_dtype_modes[in_dtype: DType, include_fp32_output: Bool]() raises:
    var sentinels = _poison_sentinels()
    var shapes = _test_shapes()
    for s_idx in range(len(sentinels)):
        var p_bits = sentinels[s_idx][0]
        var p_out = sentinels[s_idx][1]
        for sh_idx in range(len(shapes)):
            var rows = shapes[sh_idx][0]
            var inner = shapes[sh_idx][1]
            var columns = shapes[sh_idx][2]
            _verify_poisoned_case[in_dtype, in_dtype, True, False](
                rows, inner, columns, p_bits, p_out
            )
            _verify_poisoned_case[in_dtype, in_dtype, True, True](
                rows, inner, columns, p_bits, p_out
            )
            _verify_poisoned_case[in_dtype, in_dtype, False, False](
                rows, inner, columns, p_bits, p_out
            )
            comptime if include_fp32_output:
                _verify_poisoned_case[in_dtype, DType.float32, False, False](
                    rows, inner, columns, p_bits, p_out
                )


def test_should_match_zero_scratch_bit_for_bit_when_bf16_projection_receives_poisoned_buffers() raises:
    # Given: qNaN, +Inf, and large finite sentinels across BF16 modes and shapes.
    # When: Each BF16 CPU projection runs against poisoned scratch and output buffers.
    _verify_dtype_modes[DType.bfloat16, True]()
    # Then: Every output matches zero-initialized scratch bit-for-bit with full overwrite.


def test_should_match_zero_scratch_bit_for_bit_when_fp32_projection_receives_poisoned_buffers() raises:
    # Given: qNaN, +Inf, and large finite sentinels across FP32 modes and shapes.
    # When: Each FP32 CPU projection runs against poisoned scratch and output buffers.
    _verify_dtype_modes[DType.float32, False]()
    # Then: Every output matches zero-initialized scratch bit-for-bit with full overwrite.


def test_should_grow_undersized_scratch_and_overwrite_when_reused_across_shapes() raises:
    # Given: An empty reusable scratch list that grows and is poisoned between shapes.
    var reused = List[Float32]()
    var qnan = bitcast[DType.float32](UInt32(0x7FC01234))
    var sequence = List[Tuple[Int, Int, Int]](capacity=4)
    sequence.append((3, 5, 7))
    sequence.append((33, 65, 17))
    sequence.append((17, 33, 1))
    sequence.append((13, 17, 19))
    # When: Consecutive projections grow and reuse the poisoned scratch buffer.
    # Then: Capacity grows on demand and every output matches fresh zero scratch.
    for idx in range(len(sequence)):
        var rows = sequence[idx][0]
        var inner = sequence[idx][1]
        var columns = sequence[idx][2]
        var out_count = rows * columns
        for slot in range(len(reused)):
            reused[slot] = qnan
        var left = _deterministic_operand[DType.bfloat16](
            rows * inner, 7, 3, 19
        )
        var right = _deterministic_operand[DType.bfloat16](
            columns * inner, 11, 5, 17
        )
        var bias = _deterministic_operand[DType.bfloat16](1, 3, 1, 11)
        var out_reused = List[BFloat16](
            length=out_count, fill=qnan.cast[DType.bfloat16]()
        )
        var out_fresh = List[BFloat16](length=out_count, fill=BFloat16(0))
        var fresh_scratch = List[Float32](length=out_count, fill=Float32(0))
        _run_projection[DType.bfloat16, DType.bfloat16, True, False](
            left, right, bias, out_reused, reused, rows, inner, columns
        )
        _run_projection[DType.bfloat16, DType.bfloat16, True, False](
            left, right, bias, out_fresh, fresh_scratch, rows, inner, columns
        )
        assert_true(len(reused) >= out_count)
        _assert_same_bits[DType.bfloat16](out_reused, out_fresh)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
