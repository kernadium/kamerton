"""GPU allocation, left-transpose packing and lifetime for common projections.

The enclosing graph owns valid FP32 C and native transpose workspaces through
its existing terminal synchronization. Operands stay resident; no per-matmul
barrier is added. Raw capacity/allocation costs are disclosed baseline costs,
not performance claims. No parameter-role or model policy is selected.

Read, not executed: Modular's dispatch runs a BF16 product with more than one
row and column and an inner extent that is a positive multiple of 16 on its RDNA
matrix-unit kernel (v_wmma_f32_16x16x16_bf16). Those products carry the WMMA
characteristic in NUMERICS-001's hardware characteristic disclosure: subnormal
BF16 inputs and FP32 results flush to zero, and each DOT2 step rounds to FP32.
Native matrix-core use is not claimed until a run records the executed kernel.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import Pointer, ImmPointer, MutPointer
from layout import Coord, TileTensor, row_major
from kamerton_mojo.kernels.modular_matrix_multiplication import (
    native_projection,
)


struct _MaxGpuMatrixWorkspace(Movable):
    var enqueued_projection_count: UInt64
    var scratch: DeviceBuffer[DType.float32]
    var transposed_binary32: DeviceBuffer[DType.float32]
    var transposed_bfloat16: DeviceBuffer[DType.bfloat16]

    def __init__(
        out self,
        context: DeviceContext,
        result_extent: Int,
        left_extent: Int,
    ) raises:
        self.enqueued_projection_count = 0
        self.scratch = context.enqueue_create_buffer[DType.float32](
            result_extent
        )
        self.transposed_binary32 = context.enqueue_create_buffer[DType.float32](
            left_extent
        )
        self.transposed_bfloat16 = context.enqueue_create_buffer[
            DType.bfloat16
        ](left_extent)

    def require_result_extent(self, rows: Int, columns: Int) raises:
        if rows * columns > len(self.scratch):
            raise Error("native_matrix:workspace_extent_mismatch")


def _pack_left_transpose_device_kernel[
    dtype: DType
](
    source: Pointer[Scalar[dtype], ImmutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    rows: Int32,
    inner: Int32,
):
    var index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if index < Int(rows) * Int(inner):
        var row = index // Int(inner)
        var column = index % Int(inner)
        destination.unsafe_offset(index)[] = source.unsafe_offset(
            column * Int(rows) + row
        )[]


def _enqueue_max_gpu_native_matrix[
    input_dtype: DType,
    output_dtype: DType,
    transpose_b: Bool,
    with_bias: Bool = False,
](
    context: DeviceContext,
    mut workspace: _MaxGpuMatrixWorkspace,
    left: ImmPointer[
        Scalar[input_dtype], address_space=AddressSpace.GENERIC, ...
    ],
    right: ImmPointer[
        Scalar[input_dtype], address_space=AddressSpace.GENERIC, ...
    ],
    bias: ImmPointer[
        Scalar[input_dtype], address_space=AddressSpace.GENERIC, ...
    ],
    output: MutPointer[
        Scalar[output_dtype], address_space=AddressSpace.GENERIC, ...
    ],
    rows: Int,
    inner: Int,
    columns: Int,
    transpose_left: Bool = False,
) raises:
    """Execute storage adaptation and the shared numerical body, without offload."""
    workspace.require_result_extent(rows, columns)
    var native_left = left.unsafe_origin_cast[ImmutAnyOrigin]()
    if transpose_left:
        var threads = Int(DeviceContext.default_device_info.warp_size)
        var packed: Pointer[Scalar[input_dtype], MutAnyOrigin]
        comptime if input_dtype == DType.float32:
            if rows * inner > len(workspace.transposed_binary32):
                raise Error("native_matrix:workspace_extent_mismatch")
            packed = (
                rebind[DeviceBuffer[input_dtype]](workspace.transposed_binary32)
                .unsafe_ptr()
                .unsafe_origin_cast[MutAnyOrigin]()
            )
        else:
            comptime assert input_dtype == DType.bfloat16
            if rows * inner > len(workspace.transposed_bfloat16):
                raise Error("native_matrix:workspace_extent_mismatch")
            packed = (
                rebind[DeviceBuffer[input_dtype]](workspace.transposed_bfloat16)
                .unsafe_ptr()
                .unsafe_origin_cast[MutAnyOrigin]()
            )
        context.enqueue_function[
            _pack_left_transpose_device_kernel[input_dtype]
        ](
            native_left,
            packed,
            Int32(rows),
            Int32(inner),
            grid_dim=(rows * inner + threads - 1) // threads,
            block_dim=threads,
        )
        native_left = packed.as_imm()
    var a_tile = TileTensor(native_left, row_major(Coord(rows, inner)))
    var b_tile = TileTensor(
        right,
        row_major(
            Coord(columns, inner) if transpose_b else Coord(inner, columns)
        ),
    )
    var bias_tile = TileTensor(bias, row_major(Coord(1, columns)))
    var c_tile = TileTensor(
        workspace.scratch.unsafe_ptr(), row_major(Coord(rows, columns))
    )
    var output_tile = TileTensor(output, row_major(Coord(rows, columns)))
    native_projection["gpu", transpose_b, with_bias](
        c_tile,
        a_tile.as_imm(),
        b_tile.as_imm(),
        bias_tile.as_imm(),
        output_tile,
        context,
    )
    # A synchronized prediction may affirm only dispatches made by this leaf.
    workspace.enqueued_projection_count += 1
