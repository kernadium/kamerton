"""Authenticated OPT-STATE-001 linear momentum codebook, not the AdamW dynamic map."""

import hashlib
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np

from ...data_type import FloatTensor
from ..ports import OptimizerError

# contract: specified exact255-word text and corresponding1020little-endian bytes.
MUON_CODEBOOK_SHA256: Final = "064a97ac03b2131ba4feb99494c64e1ce500892f5d785d877c085be1ef41ec35"
_PACKED_SHA256: Final = "9001fd31ea1a3bb988c3e30c1ecee4e66f9b74a3b98bfad8a49541a6b8c082d4"
MUON_ZERO_CODE: Final = 127
MUON_MAXIMUM_CODE: Final = 254


@cache
def muon_codebook() -> FloatTensor:
    path = (
        Path(__file__).resolve().parents[5]
        / "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex"
    )
    if path.is_symlink() or not path.is_file():
        raise OptimizerError("Muon codebook asset must be a regular retained file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MUON_CODEBOOK_SHA256:
        raise OptimizerError("Muon codebook text SHA-256 differs")
    words = tuple(int(line, 16) for line in raw.splitlines())
    if len(words) != MUON_MAXIMUM_CODE + 1:
        raise OptimizerError("Muon codebook must have exactly255words")
    packed = b"".join(word.to_bytes(4, "little") for word in words)
    if hashlib.sha256(packed).hexdigest() != _PACKED_SHA256:
        raise OptimizerError("Muon packed codebook SHA-256 differs")
    return np.frombuffer(packed, dtype="<f4")
