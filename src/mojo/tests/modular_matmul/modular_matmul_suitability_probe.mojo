"""Tiny native API probe; not engine admission, timing or qualification."""

from std.collections import List
from std.memory import ImmPointer, MutPointer, bitcast
from std.sys import is_defined
from std.testing import assert_equal, TestSuite
from max.gpu.host import DeviceContext
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from layout import Coord, TileTensor, row_major
from linalg.matmul import matmul
from kamerton_mojo.kernels.modular_matrix_multiplication import (
    modular_matrix_multiplication,
)
from kamerton_mojo.kernels.core.forward_kernels import round_fp32_to_bf16_bits


def _bias(inner: Int) -> Float32:
    return Float32(
        0.03125 if inner >= 64 else (0.015625 if inner >= 32 else 0.001953125)
    )


def _invoke[
    target: StaticString, transpose_b: Bool, upstream_canary: Bool = False
](
    scratch: TileTensor[
        mut=True, DType.float32, address_space=AddressSpace.GENERIC, ...
    ],
    left_storage: TileTensor[
        mut=False, address_space=AddressSpace.GENERIC, ...
    ],
    right_storage: TileTensor[
        mut=False, address_space=AddressSpace.GENERIC, ...
    ],
    output: TileTensor[
        mut=True, DType.bfloat16, address_space=AddressSpace.GENERIC, ...
    ],
    ctx: Optional[DeviceContext] = None,
) raises:
    comptime assert output.rank == 2, "epilogue output must be rank two"
    comptime assert (
        output.flat_rank == 2
    ), "epilogue output must be flat rank two"
    var raw_output = TileTensor(output.ptr, output.layout)
    var bias = _bias(Int(left_storage.dim[1]()))

    @__parameter
    @always_inline
    @__copy_capture(raw_output, bias)
    def epilogue[
        dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](coords: Coord, value: SIMD[dtype, width]):
        comptime assert coords.rank == 2, "epilogue coordinate must be rank two"
        comptime assert dtype == DType.float32, "epilogue must receive FP32"
        var output_row = Int(coords[0])
        var output_column = Int(coords[1])
        comptime for lane in range(width):
            raw_output[output_row, output_column + lane] = Scalar[
                DType.bfloat16
            ](value[lane].cast[DType.float32]() + bias)

    comptime if upstream_canary:
        # Deliberately bypass the workaround: an upstream fix must fail the canary.
        matmul[
            target=target,
            transpose_b=transpose_b,
            elementwise_lambda_fn=epilogue,
            use_tf32=True,
        ](scratch, left_storage, right_storage, ctx)
    else:
        modular_matrix_multiplication[
            target=target,
            transpose_b=transpose_b,
            elementwise_lambda_fn=epilogue,
        ](scratch, left_storage, right_storage, ctx)


def _verify[
    target: StaticString, upstream_canary: Bool = False
](
    output: List[Scalar[DType.bfloat16]],
    scratch: List[Float32],
    rows: Int,
    columns: Int,
    inner: Int,
) raises -> List[UInt16]:
    assert_equal(bitcast[DType.uint16](output[0]), UInt16(0x7FC1))
    assert_equal(
        bitcast[DType.uint16](output[rows * columns + 1]), UInt16(0x7FC1)
    )
    assert_equal(scratch[rows * columns], Float32(-9))
    var result = List[UInt16]()
    for index in range(rows * columns):
        var dot = (
            Float32(inner)
            * 0.125
            * Float32(index // columns + 1)
            * Float32(index % columns + 1)
        )
        var expected = round_fp32_to_bf16_bits(dot + _bias(inner))
        var bits = bitcast[DType.uint16](output[index + 1])
        comptime if upstream_canary:
            if index > 0:
                expected = UInt16(0x7FC1)
        assert_equal(bits, expected)
        result.append(bits)
        # CPU tiled C is real scratch. CPU GEMV and GPU replace the C store.
        comptime if target == "cpu":
            assert_equal(scratch[index], dot if columns > 1 else Float32(-9))
        else:
            assert_equal(scratch[index], Float32(-9))
    return result^


def _invoke_tiled[
    target: StaticString,
    dtype: DType,
    transpose_b: Bool,
    upstream_canary: Bool = False,
](
    left_pointer: ImmPointer[
        Scalar[dtype], address_space=AddressSpace.GENERIC, ...
    ],
    right_pointer: ImmPointer[
        Scalar[dtype], address_space=AddressSpace.GENERIC, ...
    ],
    scratch_pointer: MutPointer[
        Float32, address_space=AddressSpace.GENERIC, ...
    ],
    output_pointer: MutPointer[
        Scalar[DType.bfloat16], address_space=AddressSpace.GENERIC, ...
    ],
    rows: Int,
    columns: Int,
    inner: Int,
    context: Optional[DeviceContext] = None,
) raises:
    var left_tile = TileTensor(left_pointer, row_major(Coord(rows, inner)))
    var right_tile = TileTensor(
        right_pointer,
        row_major(
            Coord(columns, inner) if transpose_b else Coord(inner, columns)
        ),
    )
    var scratch_tile = TileTensor(
        scratch_pointer, row_major(Coord(rows, columns))
    )
    var output_tile = TileTensor(
        output_pointer.unsafe_offset(1), row_major(Coord(rows, columns))
    )
    _invoke[target, transpose_b, upstream_canary](
        scratch_tile,
        left_tile.as_imm(),
        right_tile.as_imm(),
        output_tile,
        context,
    )


def _cpu_case[
    dtype: DType, transpose_b: Bool
](rows: Int, columns: Int, inner: Int) raises -> List[UInt16]:
    var left_storage = List[Scalar[dtype]](
        length=rows * inner, fill=Scalar[dtype](0.5)
    )
    var right_storage = List[Scalar[dtype]](
        length=columns * inner, fill=Scalar[dtype](0.25)
    )
    var scratch = List[Float32](length=rows * columns + 1, fill=Float32(-9))
    var output = List[Scalar[DType.bfloat16]](
        length=rows * columns + 2, fill=bitcast[DType.bfloat16](UInt16(0x7FC1))
    )
    for index in range(rows * inner):
        left_storage[index] = Scalar[dtype](Float32(index // inner + 1) * 0.5)
    for index in range(columns * inner):
        var column = index // inner if transpose_b else index % columns
        right_storage[index] = Scalar[dtype](Float32(column + 1) * 0.25)
    _invoke_tiled["cpu", dtype, transpose_b](
        left_storage.unsafe_ptr(),
        right_storage.unsafe_ptr(),
        scratch.unsafe_ptr(),
        output.unsafe_ptr(),
        rows,
        columns,
        inner,
    )
    return _verify["cpu"](output, scratch, rows, columns, inner)


def _gpu_case[
    dtype: DType, transpose_b: Bool, upstream_canary: Bool = False
](rows: Int, columns: Int, inner: Int) raises -> List[UInt16]:
    var ctx = open_max_gpu_device_context(device_id=0, api="hip")
    var a_host = ctx.enqueue_create_host_buffer[dtype](rows * inner)
    var b_host = ctx.enqueue_create_host_buffer[dtype](columns * inner)
    var c_host = ctx.enqueue_create_host_buffer[DType.float32](
        rows * columns + 1
    )
    var out_host = ctx.enqueue_create_host_buffer[DType.bfloat16](
        rows * columns + 2
    )
    ctx.synchronize()
    for index in range(rows * inner):
        a_host[index] = Scalar[dtype](Float32(index // inner + 1) * 0.5)
    for index in range(columns * inner):
        var column = index // inner if transpose_b else index % columns
        b_host[index] = Scalar[dtype](Float32(column + 1) * 0.25)
    for index in range(rows * columns + 1):
        c_host[index] = -9
    for index in range(rows * columns + 2):
        out_host[index] = bitcast[DType.bfloat16](UInt16(0x7FC1))
    var left_storage = ctx.enqueue_create_buffer[dtype](rows * inner)
    var right_storage = ctx.enqueue_create_buffer[dtype](columns * inner)
    var scratch = ctx.enqueue_create_buffer[DType.float32](rows * columns + 1)
    var output = ctx.enqueue_create_buffer[DType.bfloat16](rows * columns + 2)
    ctx.enqueue_copy(dst_buf=left_storage, src_buf=a_host)
    ctx.enqueue_copy(dst_buf=right_storage, src_buf=b_host)
    ctx.enqueue_copy(dst_buf=scratch, src_buf=c_host)
    ctx.enqueue_copy(dst_buf=output, src_buf=out_host)
    _invoke_tiled["gpu", dtype, transpose_b, upstream_canary](
        left_storage.unsafe_ptr(),
        right_storage.unsafe_ptr(),
        scratch.unsafe_ptr(),
        output.unsafe_ptr(),
        rows,
        columns,
        inner,
        ctx,
    )
    ctx.enqueue_copy(dst_buf=c_host, src_buf=scratch)
    ctx.enqueue_copy(dst_buf=out_host, src_buf=output)
    ctx.synchronize()
    var c_values = List[Float32]()
    var output_values = List[Scalar[DType.bfloat16]]()
    for index in range(rows * columns + 1):
        c_values.append(c_host[index])
    for index in range(rows * columns + 2):
        output_values.append(out_host[index])
    return _verify["gpu", upstream_canary](
        output_values, c_values, rows, columns, inner
    )


def _run_dtype_layout[
    target: StaticString, dtype: DType, transpose_b: Bool
]() raises:
    var shapes: List[Tuple[Int, Int, Int]] = [
        (32, 32, 32),
        (3, 5, 7),
        (1, 5, 64),
        (3, 1, 7),
    ]
    for shape in shapes:
        var first: List[UInt16]
        var second: List[UInt16]
        comptime if target == "cpu":
            first = _cpu_case[dtype, transpose_b](shape[0], shape[1], shape[2])
            second = _cpu_case[dtype, transpose_b](shape[0], shape[1], shape[2])
        else:
            first = _gpu_case[dtype, transpose_b](shape[0], shape[1], shape[2])
            second = _gpu_case[dtype, transpose_b](shape[0], shape[1], shape[2])
        assert_equal(first, second)
        print("PASS", target, dtype, transpose_b, shape)


def run_cases[target: StaticString]() raises:
    _run_dtype_layout[target, DType.bfloat16, False]()
    _run_dtype_layout[target, DType.bfloat16, True]()
    _run_dtype_layout[target, DType.float32, False]()
    _run_dtype_layout[target, DType.float32, True]()


def test_should_preserve_declared_bits_when_modular_matmul_runs() raises:
    # Given: Native typed buffers and a single shared vendor entry/epilogue.
    # When: Both dtypes, layouts and four shapes execute twice on the selected target.
    comptime if is_defined["KAMERTON_MATMUL_GPU_PROBE"]():
        run_cases["gpu"]()
    else:
        run_cases["cpu"]()
    # Then: FP32 values, one declared BF16 store, canaries and repeat bits agree.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
