"""Median-roof carriers, without benchmark/ranking/overshoot policy."""

import math
import statistics
from dataclasses import dataclass
from enum import StrEnum

from ..errors import ConfigurationError
from ..semantic_types import require_digest

# contract: standalone producer/schema sample denominator; not public MEAS admission.
MINIMUM_ROOF_SAMPLE_COUNT = 8
MAXIMUM_ROOF_SAMPLE_COUNT = 64


class RoofEvidenceKind(StrEnum):
    EXECUTED_PROBE = "executed_probe"


@dataclass(frozen=True, slots=True)
class RoofProbeEvidence:
    kind: RoofEvidenceKind
    probe_id: str
    executable_sha256: str
    device: str
    samples_per_second: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.kind is not RoofEvidenceKind.EXECUTED_PROBE or not self.probe_id or not self.device:
            raise ConfigurationError("roof requires one executed producer and physical device")
        require_digest(self.executable_sha256, "roof executable identity")
        if (
            not MINIMUM_ROOF_SAMPLE_COUNT
            <= len(self.samples_per_second)
            <= MAXIMUM_ROOF_SAMPLE_COUNT
        ):
            raise ConfigurationError("roof requires eight to sixty-four retained samples")
        if any(not math.isfinite(rate) or rate <= 0.0 for rate in self.samples_per_second):
            raise ConfigurationError("roof samples must be finite and positive")

    @property
    def median_per_second(self) -> float:
        return float(statistics.median(self.samples_per_second))


@dataclass(frozen=True, slots=True)
class MeasuredMachineRoofs:
    session_id: str
    compute: RoofProbeEvidence
    memory_bandwidth: RoofProbeEvidence

    def __post_init__(self) -> None:
        if not self.session_id or self.compute.device != self.memory_bandwidth.device:
            raise ConfigurationError("roof mechanisms must bind one session and exact device")
