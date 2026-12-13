"""Strong evidence types for one authenticated Linux CPU roof execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..schemas import ValidatedJsonArtifact
from ..semantic_types import ByteCount
from .roof_probe_types import VerifiedRawRoofSamples
from .roofline import MeasuredMachineRoofs


@dataclass(frozen=True, slots=True)
class CpuRoofFileIdentity:
    """Exact regular-file bytes loaded by the measurement process."""

    loaded_path: Path
    evidence_path: Path
    evidence_repository_relative_path: str
    sha256: str
    byte_count: ByteCount


@dataclass(frozen=True, slots=True)
class CpuRoofExecutable:
    """Exact repository-confined producer executable."""

    evidence_path: Path
    executed_repository_relative_path: str
    evidence_repository_relative_path: str
    sha256: str
    byte_count: ByteCount


@dataclass(frozen=True, slots=True)
class CpuRoofIdentity:
    """Logical CPU set and topology scope of the measurement."""

    vendor_id: str
    model_name: str
    architecture: str
    online_cpu_list: str
    selected_cpu_list: str
    selected_cpus: tuple[int, ...]
    selected_topology: tuple[tuple[int, int, int, int], ...]
    numa_nodes: tuple[int, ...]
    aggregate_last_level_cache_bytes: int

    @property
    def roofline_identity(self) -> str:
        """Render a complete generic roofline identity."""

        return f"{self.model_name} [{self.architecture}] cpus={self.selected_cpu_list}"


@dataclass(frozen=True, slots=True)
class CpuRoofExecutionBinding:
    """Digest-authenticated executable, CPU, build, and loaded runtime tuple."""

    sha256: str
    executable: CpuRoofExecutable
    cpu: CpuRoofIdentity
    blas_library: CpuRoofFileIdentity
    openmp_library: CpuRoofFileIdentity
    thread_count: int
    byte_order: str


@dataclass(frozen=True, slots=True)
class CpuRoofFitnessSample:
    """One exact sustained-quiet or post-measurement machine observation."""

    sample_index: int
    elapsed_nanoseconds: int
    load_average_1m: float
    cpu_temperature_millicelsius: int
    memory_total_kibibytes: int
    memory_available_kibibytes: int
    swap_total_kibibytes: int
    swap_free_kibibytes: int
    cpu_stat_counters: tuple[int, ...]
    swap_pages_in: int
    swap_pages_out: int


@dataclass(frozen=True, slots=True)
class VerifiedCpuRoofFitness:
    """Authenticated sustained preflight, visibility scope, and postflight state."""

    scope_fields: tuple[str, ...]
    preflight_start_monotonic_nanoseconds: int
    preflight_samples: tuple[CpuRoofFitnessSample, ...]
    postflight_sample: CpuRoofFitnessSample
    absolute_temperature_drift_millicelsius: int
    postflight_limits_passed: bool


@dataclass(frozen=True, slots=True)
class VerifiedCpuRoofProbeReport:
    """A CPU report whose identities, counts, witnesses, rates, and medians reproduce."""

    artifact: ValidatedJsonArtifact
    session_id: str
    execution_binding: CpuRoofExecutionBinding
    measurement_binding_sha256: str
    fitness: VerifiedCpuRoofFitness
    compute: VerifiedRawRoofSamples
    memory_bandwidth: VerifiedRawRoofSamples
    roofs: MeasuredMachineRoofs
    before_load_average_1m: float
    after_load_average_1m: float


__all__ = [
    "CpuRoofExecutable",
    "CpuRoofExecutionBinding",
    "CpuRoofFileIdentity",
    "CpuRoofFitnessSample",
    "CpuRoofIdentity",
    "VerifiedCpuRoofFitness",
    "VerifiedCpuRoofProbeReport",
]
