"""Data-dependent TOL-001 floors for decoded Hybrid-q8 training moments."""

from typing import Final

import numpy as np

from ...data_type import Float64Tensor, immutable_float64_tensor
from ...diagnostics.norm2 import upper_bound_norm2
from ...errors import CanonicalReferenceError
from ..state_persistence.codec import (
    CODEC_BLOCK_SIZE,
    SIGNED_FIRST_MOMENT_CODEBOOK,
    UNSIGNED_SECOND_MOMENT_CODEBOOK,
    BlockwiseMomentEncoding,
    decode_moment,
)
from .q8_tolerance_records import Q8BlockReconstructionFloor, Q8MomentReconstructionFloor

_Q8_REASON_ID: Final = "q8_data_dependent_reconstruction"


def _immutable_floor(value: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> Float64Tensor:
    if value.size == 0 or not bool(np.isfinite(value).all()) or bool((value < 0.0).any()):
        raise CanonicalReferenceError("q8 floors must be nonempty, finite, and nonnegative")
    return immutable_float64_tensor(value)


def _floor_norm(value: Float64Tensor) -> float:
    return upper_bound_norm2(value, "q8 reconstruction floor")


def _reachable_scales(scale: np.float32) -> tuple[np.float32, ...]:
    # TOL-001: both lawful adjacent fp32 scale quanta remain candidates.
    candidates = (
        np.nextafter(scale, np.float32(-np.inf), dtype=np.float32),
        scale,
        np.nextafter(scale, np.float32(np.inf), dtype=np.float32),
    )
    return tuple(
        candidate
        for candidate in candidates
        if bool(np.isfinite(candidate)) and float(candidate) >= 0.0
    )


def _adjacent_spacing(
    magnitudes: np.ndarray[tuple[int], np.dtype[np.float64]], value: float
) -> float:
    insertion = int(np.searchsorted(magnitudes, value, side="left"))
    if insertion == 0:
        return float(magnitudes[1] - magnitudes[0])
    if insertion == magnitudes.size:
        return float(magnitudes[-1] - magnitudes[-2])
    if magnitudes[insertion] == value and insertion + 1 < magnitudes.size:
        return max(
            float(magnitudes[insertion] - magnitudes[insertion - 1]),
            float(magnitudes[insertion + 1] - magnitudes[insertion]),
        )
    return float(magnitudes[insertion] - magnitudes[insertion - 1])


def _block_floor(
    *,
    block_number: int,
    golden_scale: np.float32,
    decoded_flat: np.ndarray[tuple[int], np.dtype[np.float32]],
    magnitudes: np.ndarray[tuple[int], np.dtype[np.float64]],
) -> Q8BlockReconstructionFloor:
    start = block_number * CODEC_BLOCK_SIZE
    stop = min(start + CODEC_BLOCK_SIZE, decoded_flat.size)
    reachable = _reachable_scales(golden_scale)
    limits = np.empty(stop - start, dtype=np.float64)
    for offset, decoded_value in enumerate(decoded_flat[start:stop]):
        decoded_magnitude = abs(float(decoded_value))
        reachable_steps: list[float] = []
        for scale in reachable:
            normalized = 0.0 if float(scale) == 0.0 else decoded_magnitude / float(scale)
            reachable_steps.append(float(scale) * _adjacent_spacing(magnitudes, normalized))
        limits[offset] = max(reachable_steps)
    immutable_limits = _immutable_floor(limits)
    return Q8BlockReconstructionFloor(
        block_number=block_number,
        start_flat_index=start,
        stop_flat_index=stop,
        golden_scale_bits=int(np.asarray(golden_scale).view(np.uint32).item()),
        reachable_scale_bits=tuple(
            int(np.asarray(scale).view(np.uint32).item()) for scale in reachable
        ),
        per_coordinate_absolute_limits=immutable_limits,
        absolute_limit=_floor_norm(immutable_limits),
        physical_reason_id=_Q8_REASON_ID,
    )


def derive_q8_reconstruction_floor(
    encoding: BlockwiseMomentEncoding,
) -> Q8MomentReconstructionFloor:
    """Derive per-block reachable-scale steps without inspecting a candidate encoding."""

    if type(encoding) is not BlockwiseMomentEncoding:
        raise CanonicalReferenceError("encoding must be an exact BlockwiseMomentEncoding")
    codebook = (
        SIGNED_FIRST_MOMENT_CODEBOOK
        if encoding.kind == "signed_first_moment"
        else UNSIGNED_SECOND_MOMENT_CODEBOOK
    )
    magnitudes = np.unique(np.abs(codebook.astype(np.float64)))
    decoded_flat = decode_moment(encoding).reshape(-1)
    blocks = tuple(
        _block_floor(
            block_number=block_number,
            golden_scale=golden_scale,
            decoded_flat=decoded_flat,
            magnitudes=magnitudes,
        )
        for block_number, golden_scale in enumerate(encoding.moment_scale)
    )
    all_limits = np.concatenate([block.per_coordinate_absolute_limits for block in blocks]).reshape(
        encoding.moment_code.shape
    )
    immutable_limits = _immutable_floor(all_limits)
    return Q8MomentReconstructionFloor(
        kind=encoding.kind,
        shape=encoding.moment_code.shape,
        blocks=blocks,
        per_coordinate_absolute_limits=immutable_limits,
        absolute_limit=_floor_norm(immutable_limits),
        code_distance_is_diagnostic_only=True,
        scale_distance_is_diagnostic_only=True,
        physical_reason_id=_Q8_REASON_ID,
    )


__all__ = [
    "Q8BlockReconstructionFloor",
    "Q8MomentReconstructionFloor",
    "derive_q8_reconstruction_floor",
]
