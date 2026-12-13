"""One native CPU/GPU tuned-GEMM entry over packed rank-two operands.

CPU FP32 C is disclosed scratch; GPU epilogues replace its final store. Callers
own allocation, any permitted packing, bias round-in and the declared output.
"""

from max.gpu.host import DeviceContext
from layout import Coord, TileTensor, row_major
from linalg.matmul import matmul
from linalg.utils import elementwise_epilogue_type


def modular_matrix_multiplication[
    target: StaticString,
    transpose_b: Bool = False,
    elementwise_lambda_fn: Optional[elementwise_epilogue_type] = None,
](
    result: TileTensor[mut=True, address_space=AddressSpace.GENERIC, ...],
    left: TileTensor[mut=False, address_space=AddressSpace.GENERIC, ...],
    right: TileTensor[mut=False, address_space=AddressSpace.GENERIC, ...],
    context: Optional[DeviceContext] = None,
) raises:
    """Apply the same-bytes column rewrite on both devices, for every K/type."""
    comptime assert result.rank == 2 and result.flat_rank == 2
    comptime assert left.rank == 2 and left.flat_rank == 2
    comptime assert right.rank == 2 and right.flat_rank == 2
    comptime if transpose_b:
        if Int(result.dim[1]()) == 1:
            # Modular#7246: (1,K) and (K,1) describe the same
            # contiguous K values. No copy, K/type filter or device branch.
            var column = TileTensor(
                right.ptr, row_major(Coord(Int(left.dim[1]()), 1))
            )
            matmul[
                target=target,
                transpose_b=False,
                elementwise_lambda_fn=elementwise_lambda_fn,
                use_tf32=True,
            ](result, left, column.as_imm(), context)
            return
    matmul[
        target=target,
        transpose_b=transpose_b,
        elementwise_lambda_fn=elementwise_lambda_fn,
        use_tf32=True,
    ](result, left, right, context)


def native_projection[
    target: StaticString,
    transpose_b: Bool = False,
    with_bias: Bool = False,
](
    scratch: TileTensor[
        mut=True, DType.float32, address_space=AddressSpace.GENERIC, ...
    ],
    left: TileTensor[mut=False, address_space=AddressSpace.GENERIC, ...],
    right: TileTensor[mut=False, address_space=AddressSpace.GENERIC, ...],
    bias: TileTensor[mut=False, address_space=AddressSpace.GENERIC, ...],
    output: TileTensor[mut=True, address_space=AddressSpace.GENERIC, ...],
    context: Optional[DeviceContext] = None,
) raises:
    """Shared FP32 dot/bias body and sole declared output store.

    Inputs already have their declared native storage dtype. The bias is a
    one-row view over that already-rounded dtype. No BF16 C precedes bias.
    Allocation, transpose packing, launch and finite-status publication stay
    with the named storage/launch adapters.
    """
    # output[row,column] = cast_output(sum_inner(left*right) + optional_bias).
    comptime assert output.rank == 2 and output.flat_rank == 2
    comptime assert bias.rank == 2 and bias.flat_rank == 2
    var raw_output = TileTensor(output.ptr, output.layout)
    var raw_bias = TileTensor(bias.ptr, bias.layout)

    @__parameter
    @always_inline
    @__copy_capture(raw_output, raw_bias)
    def epilogue[
        dtype: DType, width: SIMDLength, *, alignment: Int = 1
    ](coords: Coord, value: SIMD[dtype, width]):
        comptime assert coords.rank == 2, "epilogue coordinate must be rank two"
        comptime assert dtype == DType.float32
        var output_row = Int(coords[0])
        var output_column = Int(coords[1])
        comptime for lane in range(width):
            var result = value[lane].cast[DType.float32]()
            comptime if with_bias:
                result = (
                    result
                    + raw_bias[0, output_column + lane].cast[DType.float32]()
                )
            raw_output[output_row, output_column + lane] = result.cast[
                output.dtype
            ]()

    modular_matrix_multiplication[
        target=target,
        transpose_b=transpose_b,
        elementwise_lambda_fn=epilogue,
    ](scratch, left, right, context)
