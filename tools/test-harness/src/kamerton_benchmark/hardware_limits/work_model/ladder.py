"""Log-working-set measured-rung selection, with exact format/provider joins."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

from ..errors import ConfigurationError
from ..probe_reports.cpu_roof_probe_fitness import format_postflight_failure_message
from ..probe_reports.cpu_roof_probe_types import VerifiedCpuRoofProbeReport
from ..probe_reports.roof_probe_types import VerifiedRoofProbeReport
from ..schemas import JsonObject
from ..semantic_types import require_digest
from .model_types import FloatFormat, MatrixFormat, extent, positive_finite, total

# derived: matrix dimensions are exactly (rows, contraction, columns).
_MATRIX_RANK = 3


@dataclass(frozen=True, slots=True)
class MeasuredRung:
    context_sha256: str
    provider: str
    report_sha256: str
    matrix_format: MatrixFormat
    matrix_shape: tuple[int, int, int]
    operations_per_second: float
    memory_bytes_per_second: float
    memory_working_set_bytes: int
    device: str
    # Power profile observed in the verified acquisition receipt (e.g. "performance").
    power_profile: str
    # Digest of the complete observed power policy and boot identity in the receipt.
    power_policy_sha256: str
    # The cache the probe queried: the selected CPUs' aggregate last-level cache, or GPU L2.
    cache_bytes: int | None = None
    # Structured hardware identity from the verified probe report (never parsed from display text).
    cpu_model_name: str | None = None
    gpu_architecture: str | None = None
    gpu_pci_bus_id: str | None = None

    def __post_init__(self) -> None:
        for digest in (self.context_sha256, self.report_sha256, self.power_policy_sha256):
            require_digest(digest, "measured rung context/report/power policy")
        if (
            not self.provider
            or not self.device
            or not isinstance(self.power_profile, str)
            or not self.power_profile.strip()
            or len(self.matrix_shape) != _MATRIX_RANK
        ):
            raise ConfigurationError("measured rung lacks its physical producer/shape identity")
        for value in (*self.matrix_shape, self.memory_working_set_bytes):
            if extent(value) == 0:
                raise ConfigurationError("measured rung dimensions/extents must be positive")
        for rate in (self.operations_per_second, self.memory_bytes_per_second):
            if not positive_finite(rate):
                raise ConfigurationError("measured rung rates must be finite and positive")

    @property
    def matrix_working_set_bytes(self) -> int:
        return matrix_footprint(self.matrix_shape, self.matrix_format)


def matrix_footprint(shape: tuple[int, int, int], formats: MatrixFormat) -> int:
    rows, contraction, columns = shape
    operand_bytes, output_bytes = formats.working_set_element_bytes
    return total(
        (
            extent(rows, contraction, operand_bytes),
            extent(contraction, columns, operand_bytes),
            extent(rows, columns, output_bytes),
        )
    )


def rung_from_verified_report(
    report: VerifiedCpuRoofProbeReport | VerifiedRoofProbeReport,
    context_sha256: str,
    *,
    power_profile: str,
    power_policy_sha256: str,
) -> MeasuredRung:
    """Never turn a schema-only document, scalar assertion or unverified GPU witness into a rung."""
    cpu_model_name: str | None = None
    gpu_architecture: str | None = None
    gpu_pci_bus_id: str | None = None
    if type(report) is VerifiedCpuRoofProbeReport:
        if not report.fitness.postflight_limits_passed:
            raise ConfigurationError(
                format_postflight_failure_message(
                    report.fitness, detail="no measured rung is admitted"
                )
            )
        provider = "openblas"
        device = report.execution_binding.cpu.roofline_identity
        cache = report.execution_binding.cpu.aggregate_last_level_cache_bytes
        cpu_model_name = report.execution_binding.cpu.model_name.strip() or None
    elif type(report) is VerifiedRoofProbeReport:
        provider = "rocblas"
        device = report.execution_binding.device.roofline_identity
        cache = report.execution_binding.device.l2_cache_bytes
        gpu_architecture = report.execution_binding.device.architecture.strip() or None
        gpu_pci_bus_id = report.execution_binding.device.pci_bus_id.strip().casefold() or None
    else:
        raise ConfigurationError("rungs require the full native-probe verifier result")
    compute = cast(JsonObject, report.artifact.document["compute"])
    dimensions = cast(JsonObject, compute["dimensions"])
    bandwidth = cast(JsonObject, report.artifact.document["memory_bandwidth"])
    formats = MatrixFormat(
        cast(FloatFormat, compute["datatype"]),
        "fp32",
        cast(FloatFormat, compute["output_datatype"]),
    )
    return MeasuredRung(
        context_sha256=context_sha256,
        provider=provider,
        report_sha256=report.artifact.sha256,
        matrix_format=formats,
        matrix_shape=(
            int(cast(str, dimensions["rows"])),
            int(cast(str, dimensions["contraction"])),
            int(cast(str, dimensions["columns"])),
        ),
        operations_per_second=report.compute.median_per_second,
        memory_bytes_per_second=report.memory_bandwidth.median_per_second,
        memory_working_set_bytes=extent(2, int(cast(str, bandwidth["buffer_bytes"]))),
        device=device,
        power_profile=power_profile,
        cache_bytes=cache,
        power_policy_sha256=power_policy_sha256,
        cpu_model_name=cpu_model_name,
        gpu_architecture=gpu_architecture,
        gpu_pci_bus_id=gpu_pci_bus_id,
    )


@dataclass(frozen=True, slots=True)
class RungSelection:
    rung: MeasuredRung
    requested_working_set_bytes: int
    off_ladder: bool
    square_ladder_shape_approximation: bool


def select_compute_rung(
    rungs: tuple[MeasuredRung, ...],
    context: tuple[str, str],
    shape: tuple[int, int, int],
    formats: MatrixFormat,
) -> RungSelection | None:
    """Select the nearest logarithmic footprint and disclose factor-two end-of-ladder distance.

    A nearest square footprint is an approximation for thin/rectangular GEMMs,
    not a promise of an achievable rate at that shape. No maximum/best sample
    replaces the neutral per-rung median, and no extrapolated distance is emitted.
    """
    matched = tuple(
        rung
        for rung in rungs
        if (rung.context_sha256, rung.provider) == context and rung.matrix_format == formats
    )
    if not matched:
        return None
    footprints = tuple(rung.matrix_working_set_bytes for rung in matched)
    requested = matrix_footprint(shape, formats)
    # Stable report-digest tie breaking avoids caller/list-order favoritism.
    chosen = min(
        matched,
        key=lambda rung: (
            abs(math.log(rung.matrix_working_set_bytes) - math.log(requested)),
            rung.report_sha256,
        ),
    )
    return RungSelection(
        chosen,
        requested,
        not min(footprints) / 2 <= requested <= max(footprints) * 2,
        chosen.matrix_shape != shape,
    )
