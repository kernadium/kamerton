"""Backend-neutral GRAPH-001 program metadata and native working extents."""

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.kernels.errors import KernelError


@fieldwise_init
struct _ModelWorkingExtents(Copyable, Movable):
    var matrix_result: Int
    var transposed_left: Int


def _model_working_extents(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
) raises KernelError -> _ModelWorkingExtents:
    """Bound all forward and reverse GEMM workspaces without a device branch."""
    var width = UInt64(
        max(
            max(model.input_width(), model.model_width()),
            max(model.intermediate_width(), model.output_width()),
        )
    )
    var rows = max(UInt64(workload.batch_size()), width)
    if width == 0 or rows == 0 or rows > UInt64(Int32.MAX) // width:
        raise KernelError.extent_overflow
    var extent = Int(rows * width)
    return _ModelWorkingExtents(extent, extent)
