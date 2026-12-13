"""Independent specified Q8 encoding/decoding; shared tables are format data only."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from kamerton_canonical.optimizer.state_persistence._codebook_data import (
    SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX,
    UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray, stored_array

BLOCK_SIZE = 256
MATRIX_THRESHOLD = 4096
CODEBOOK_BYTE_COUNT = 1024
SIGNED_DIGEST = "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c"
UNSIGNED_DIGEST = "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"


def codebook(*, second: bool) -> torch.Tensor:
    words = (
        UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX
        if second
        else SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX
    )
    payload = b"".join(int(word, 16).to_bytes(4, "little") for word in words.split())
    digest = UNSIGNED_DIGEST if second else SIGNED_DIGEST
    if len(payload) != CODEBOOK_BYTE_COUNT or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("first witness shared Q8 codebook identity differs")
    return torch.from_numpy(np.frombuffer(payload, dtype="<f4").copy()).to(torch.float64)


@dataclass(frozen=True, slots=True)
class Q8Moment:
    codes: StoredArray
    scales: StoredArray
    second: bool

    def __post_init__(self) -> None:
        if self.codes.dtype != "uint8" or self.scales.dtype != "fp32":
            raise ValueError("Q8 codes/scales have wrong storage dtype")
        count = len(self.codes.payload)
        if self.scales.shape != ((count + BLOCK_SIZE - 1) // BLOCK_SIZE,):
            raise ValueError("Q8 scales do not close the tensor-local block inventory")
        scales = self.scales.array()
        if bool((scales < 0).any()) or bool(np.signbit(scales).any()):
            raise ValueError("Q8 scale must be finite nonnegative with positive zero")
        zero = 0 if self.second else 127
        flat = self.codes.array().reshape(-1)
        for block, scale in enumerate(scales):
            codes = flat[block * BLOCK_SIZE : (block + 1) * BLOCK_SIZE]
            if float(scale) == 0.0 and bool((codes != zero).any()):
                raise ValueError("zero Q8 scale requires canonical zero codes")
            endpoints = (255,) if self.second else (0, 255)
            if float(scale) > 0.0 and not any(bool((codes == code).any()) for code in endpoints):
                raise ValueError("positive Q8 scale lacks an encoder endpoint")


type StoredMoment = StoredArray | Q8Moment


def decode_moment(value: StoredMoment) -> torch.Tensor:
    """Exact product of two fp32 operands, followed by the mandatory R32 store."""
    if isinstance(value, StoredArray):
        if value.dtype != "fp32":
            raise ValueError("logical moment requires fp32 storage")
        return value.tensor()
    table = codebook(second=value.second)
    codes = torch.from_numpy(value.codes.array().copy()).to(torch.int64).reshape(-1)
    scales = value.scales.tensor()[torch.arange(codes.numel()) // BLOCK_SIZE]
    return (scales * table[codes]).to(torch.float32).to(torch.float64).reshape(value.codes.shape)


def encode_moment(name: str, logical: torch.Tensor, *, second: bool) -> Q8Moment:
    """Absmax, R32 quotient, f64 distances and lower-code ties, independently composed."""
    if logical.device.type != "cpu" or logical.dtype != torch.float64:
        raise ValueError("Q8 input must be a CPU binary64 container of fp32 logical values")
    stored = logical.to(torch.float32).to(torch.float64)
    if not bool(torch.isfinite(stored).all()) or (second and bool((stored < 0).any())):
        raise ValueError("Q8 logical moment is nonfinite or negative for second moment")
    if not torch.equal(logical, stored):
        raise ValueError("Q8 input was not materialized to fp32 before encoding")
    table = codebook(second=second)
    flat = stored.reshape(-1)
    all_codes = torch.empty(flat.numel(), dtype=torch.uint8)
    scales: list[torch.Tensor] = []
    for start in range(0, flat.numel(), BLOCK_SIZE):
        block = flat[start : start + BLOCK_SIZE]
        scale = torch.max(torch.abs(block))
        scales.append(scale)
        if float(scale) == 0.0:
            all_codes[start : start + block.numel()] = 0 if second else 127
        else:
            normalized = (block / scale).to(torch.float32).to(torch.float64)
            distance = torch.abs(normalized[:, None] - table[None, :])
            # torch.argmin returns the first minimum in increasing code order.
            all_codes[start : start + block.numel()] = torch.argmin(distance, dim=1).to(torch.uint8)
    return Q8Moment(
        stored_array(f"{name}.moment_code", all_codes.reshape(logical.shape), "uint8"),
        stored_array(f"{name}.moment_scale", torch.stack(scales)),
        second,
    )


def moment_records(value: StoredMoment) -> tuple[StoredArray, ...]:
    return (value,) if isinstance(value, StoredArray) else (value.codes, value.scales)


def reencode_changed_blocks(
    prior: Q8Moment, logical: torch.Tensor, changed: torch.Tensor
) -> Q8Moment:
    """Keep wholly unchanged blocks byte-identical; encode each changed complete block once."""
    if logical.shape != prior.codes.shape or changed.shape != logical.shape:
        raise ValueError("changed-block shape differs from the stored Q8 tensor")
    if changed.dtype != torch.bool:
        raise ValueError("changed-block mask must be boolean")
    old_codes = prior.codes.array().copy().reshape(-1)
    old_scales = prior.scales.array().copy()
    flat, mask = logical.reshape(-1), changed.reshape(-1)
    for start in range(0, flat.numel(), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, flat.numel())
        if not bool(mask[start:stop].any()):
            continue
        replacement = encode_moment("block", flat[start:stop], second=prior.second)
        old_codes[start:stop] = replacement.codes.array()
        old_scales[start // BLOCK_SIZE] = replacement.scales.array()[0]
    return Q8Moment(
        StoredArray(prior.codes.name, "uint8", prior.codes.shape, old_codes.tobytes()),
        StoredArray(prior.scales.name, "fp32", prior.scales.shape, old_scales.tobytes()),
        prior.second,
    )
