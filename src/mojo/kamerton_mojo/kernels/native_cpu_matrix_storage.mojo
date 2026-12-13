"""CPU native-storage projection adapter; numerical projection is shared with GPU.

The caller owns packed native operands and 4*M*N bytes of reusable FP32 C
scratch. The pinned MAX CPU worker's FTZ/DAZ matrix route is disclosed:
subnormal inputs and subnormal results flush to zero. The per-thread wrapper
restores its prior MXCSR; the scope of non-matmul CPU operations is tested
separately.
"""

from std.collections import List
from layout import Coord, TileTensor, row_major

from kamerton_mojo.kernels.errors import KernelError
from kamerton_mojo.kernels.modular_matrix_multiplication import (
    native_projection,
)


def _prepare_cpu_scratch(mut scratch: List[Float32], element_count: Int):
    if len(scratch) < element_count:
        scratch.resize(element_count, Float32(0))


def execute_cpu_projection_into[
    input_dtype: DType,
    output_dtype: DType,
    transpose_b: Bool,
    with_bias: Bool = False,
](
    left_storage: List[Scalar[input_dtype]],
    right_storage: List[Scalar[input_dtype]],
    bias_storage: List[Scalar[input_dtype]],
    mut output: List[Scalar[output_dtype]],
    mut scratch: List[Float32],
    rows: Int,
    inner: Int,
    columns: Int,
) raises KernelError:
    """Run the common CPU projection into a caller-owned typed output buffer."""
    _prepare_cpu_scratch(scratch, rows * columns)
    var a_tile = TileTensor(
        left_storage.unsafe_ptr(), row_major(Coord(rows, inner))
    )
    var b_tile = TileTensor(
        right_storage.unsafe_ptr(),
        row_major(
            Coord(columns, inner) if transpose_b else Coord(inner, columns)
        ),
    )
    var bias_tile = TileTensor(
        bias_storage.unsafe_ptr(),
        row_major(Coord(1, columns if with_bias else 1)),
    )
    var c_tile = TileTensor(
        scratch.unsafe_ptr(), row_major(Coord(rows, columns))
    )
    var output_tile = TileTensor(
        output.unsafe_ptr(), row_major(Coord(rows, columns))
    )
    try:
        native_projection["cpu", transpose_b, with_bias](
            c_tile,
            a_tile.as_imm(),
            b_tile.as_imm(),
            bias_tile.as_imm(),
            output_tile,
        )
    except _:
        raise KernelError.unsupported_view_or_dtype
