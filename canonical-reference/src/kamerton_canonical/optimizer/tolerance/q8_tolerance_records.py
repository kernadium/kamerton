"""Canonical judge Q8 wire facts and floor records, without moment codec execution."""

from dataclasses import dataclass
from typing import Final, Literal, final

from ...data_type import Float64Tensor

type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]
CODEC_BLOCK_SIZE: Final = 256


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Q8BlockReconstructionFloor:
    """Retain one block's golden scale neighborhood and local codec steps."""

    block_number: int
    start_flat_index: int
    stop_flat_index: int
    golden_scale_bits: int
    reachable_scale_bits: tuple[int, ...]
    per_coordinate_absolute_limits: Float64Tensor
    absolute_limit: float
    physical_reason_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Q8MomentReconstructionFloor:
    """Carry the data-dependent decoded-logical-moment floor for one q8 tensor."""

    kind: MomentKind
    shape: tuple[int, ...]
    blocks: tuple[Q8BlockReconstructionFloor, ...]
    per_coordinate_absolute_limits: Float64Tensor
    absolute_limit: float
    code_distance_is_diagnostic_only: bool
    scale_distance_is_diagnostic_only: bool
    physical_reason_id: str
