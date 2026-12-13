"""Strong evidence types for one authenticated ROCm machine-roof execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..schemas import ValidatedJsonArtifact
from ..semantic_types import ByteCount, Sha256Digest
from .roofline import MeasuredMachineRoofs


@dataclass(frozen=True, slots=True)
class RoofProbeExecutable:
    """Exact repository-confined bytes that produced the measurement."""

    evidence_path: Path
    executed_repository_relative_path: str
    evidence_repository_relative_path: str
    sha256: Sha256Digest
    byte_count: ByteCount


@dataclass(frozen=True, slots=True)
class RoofProbeDevice:
    """Physical ROCm device identity retained with the two probes."""

    ordinal: int
    name: str
    architecture: str
    pci_bus_id: str
    total_global_memory_bytes: int
    l2_cache_bytes: int

    @property
    def roofline_identity(self) -> str:
        """Render the exact identity carried into the generic roofline model."""

        return f"{self.name} [{self.architecture}] pci={self.pci_bus_id}"


@dataclass(frozen=True, slots=True)
class RoofProbeRuntime:
    """Runtime versions active in the measurement process."""

    hip_runtime_version: int
    hip_driver_version: int
    rocblas_version: str
    compiler_id: str
    compiler_version: str
    build_type: str
    kernel_release: str
    byte_order: str
    hip_library: tuple[str, str, int]
    rocblas_library: tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class RoofProbeExecutionBinding:
    """Digest-authenticated executable, device, architecture, and runtime tuple."""

    sha256: str
    executable: RoofProbeExecutable
    device: RoofProbeDevice
    runtime: RoofProbeRuntime


@dataclass(frozen=True, slots=True)
class VerifiedRawRoofSamples:
    """Raw synchronized durations and their independently reproduced rates."""

    warmup_iterations: int
    iterations_per_sample: int
    work_per_iteration: int
    durations_nanoseconds: tuple[int, ...]
    rates_per_second: tuple[float, ...]
    median_per_second: float


@dataclass(frozen=True, slots=True)
class VerifiedRoofProbeReport:
    """A schema-valid report whose identities, counts, rates, and medians reproduce."""

    artifact: ValidatedJsonArtifact
    session_id: str
    execution_binding: RoofProbeExecutionBinding
    measurement_binding_sha256: str
    compute: VerifiedRawRoofSamples
    memory_bandwidth: VerifiedRawRoofSamples
    roofs: MeasuredMachineRoofs


__all__ = [
    "RoofProbeDevice",
    "RoofProbeExecutable",
    "RoofProbeExecutionBinding",
    "RoofProbeRuntime",
    "VerifiedRawRoofSamples",
    "VerifiedRoofProbeReport",
]
