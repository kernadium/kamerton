"""Exact neuron-local row/column momentum block layout, independent of NS orientation."""

from collections.abc import Iterator
from typing import Final

from ...configuration import GraphParameterRole
from ..ports import OptimizerError, OptimizerParameterMetadata

# contract: every D-element neuron slice uses blocks of at most256; no threshold.
MUON_BLOCK_SIZE: Final = 256
_MATRIX_RANK: Final = 2
MUON_MATRIX_ROLES: Final = frozenset(
    {
        "block_up_projection_weight",
        "block_gate_projection_weight",
        "block_down_projection_weight",
    }
)
type MuonBlockIndex = tuple[int | slice, int | slice]


def is_muon_parameter(specification: OptimizerParameterMetadata) -> bool:
    return specification.graph_role in MUON_MATRIX_ROLES


def muon_scale_shape(shape: tuple[int, ...], role: GraphParameterRole) -> tuple[int, int]:
    if role not in MUON_MATRIX_ROLES or len(shape) != _MATRIX_RANK or min(shape) <= 0:
        raise OptimizerError("Muon momentum requires a canonical up/gate/down matrix role")
    if role == "block_down_projection_weight":
        model_width, intermediate_width = shape
        return ((model_width + MUON_BLOCK_SIZE - 1) // MUON_BLOCK_SIZE, intermediate_width)
    intermediate_width, model_width = shape
    return (intermediate_width, (model_width + MUON_BLOCK_SIZE - 1) // MUON_BLOCK_SIZE)


def muon_blocks(
    shape: tuple[int, ...],
    role: GraphParameterRole,
) -> Iterator[tuple[MuonBlockIndex, tuple[int, int]]]:
    """Yield one complete neuronal slice block and its rank-two scale coordinate."""
    scales = muon_scale_shape(shape, role)
    if role == "block_down_projection_weight":
        for block_number in range(scales[0]):
            start = block_number * MUON_BLOCK_SIZE
            stop = min(start + MUON_BLOCK_SIZE, shape[0])
            for neuron in range(shape[1]):
                yield (slice(start, stop), neuron), (block_number, neuron)
    else:
        for neuron in range(shape[0]):
            for block_number in range(scales[1]):
                start = block_number * MUON_BLOCK_SIZE
                stop = min(start + MUON_BLOCK_SIZE, shape[1])
                yield (neuron, slice(start, stop)), (neuron, block_number)
