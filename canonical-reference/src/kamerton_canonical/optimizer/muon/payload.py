"""Muon-owned momentum and FP32-only AdamW remainder payload, tagged by outer state."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import final

from ...data_type import FloatTensor
from .codec import MuonMomentumEncoding

type StoredMuonMomentum = FloatTensor | MuonMomentumEncoding


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class MuonHybridPayload:
    """Persist only momentum for Muon matrices and two moments for the remainder."""

    muon_momentum: Mapping[str, StoredMuonMomentum]
    first_moment: Mapping[str, FloatTensor]
    second_moment: Mapping[str, FloatTensor]
