"""Neutral authentication and recomputation of executed ROCm roof reports."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, SchemaName, SchemaRepository
from ..semantic_types import ByteCount, Sha256Digest
from .common import (
    checked_product,
    identity_text,
    object_field,
    positive_uint64_field,
    require_probe_binding,
    resolve_repository_root,
    unsigned_64,
)
from .cpu_roof_probe_binding import nul_delimited_sha256
from .cpu_roof_probe_files import canonical_repository_relative_text, verify_file_bytes
from .native_source import source_json, verified_probe_source
from .output_witness import require_full_witness, uniform_copy_sha256, uniform_output_sha256
from .roof_probe_types import (
    RoofProbeDevice,
    RoofProbeExecutable,
    RoofProbeExecutionBinding,
    RoofProbeRuntime,
    VerifiedRawRoofSamples,
    VerifiedRoofProbeReport,
)
from .roofline import MeasuredMachineRoofs, RoofEvidenceKind, RoofProbeEvidence
from .sample_series import verify_raw_samples

_BINDING_DOMAIN = "kamerton-diagnostic-rocm-execution-binding-v1"
_MEASUREMENT_BINDING_DOMAIN = "kamerton-diagnostic-rocm-measurement-binding-v1"
# derived: at least two dense-ones terms distinguish a contraction from a scalar product.
_MINIMUM_WITNESS_CONTRACTION_TERMS = 2


@dataclass(frozen=True, slots=True)
class _MeasurementBindingContext:
    report: JsonObject
    session_id: str
    execution_binding_sha256: str
    compute_document: JsonObject
    bandwidth_document: JsonObject
    compute: VerifiedRawRoofSamples
    bandwidth: VerifiedRawRoofSamples


def load_verified_roof_probe_report(
    report_path: str | Path,
    *,
    repository_root: str | Path | None = None,
    schema_repository: SchemaRepository | None = None,
) -> VerifiedRoofProbeReport:
    """Load a standalone report and independently verify every evidence boundary."""

    repository = schema_repository or SchemaRepository.project_default()
    artifact = repository.load_validated_artifact(SchemaName.ROOF_PROBE_REPORT, report_path)
    root = resolve_repository_root(repository_root, "roof-probe")
    binding_document = object_field(artifact.document, "execution_binding")
    binding = _verify_execution_binding(binding_document, root)
    compute_document = object_field(artifact.document, "compute")
    bandwidth_document = object_field(artifact.document, "memory_bandwidth")
    require_probe_binding(compute_document, binding.sha256, "roof probe")
    require_probe_binding(bandwidth_document, binding.sha256, "roof probe")
    compute = _verify_compute_probe(compute_document, binding.runtime.byte_order)
    memory_bandwidth = _verify_bandwidth_probe(bandwidth_document, binding.device.l2_cache_bytes)
    session_id = cast(str, artifact.document["session_id"])
    measurement_binding_sha256 = _verify_measurement_binding(
        _MeasurementBindingContext(
            artifact.document,
            session_id,
            binding.sha256,
            compute_document,
            bandwidth_document,
            compute,
            memory_bandwidth,
        )
    )
    roofs = _generic_roofs(
        session_id,
        binding,
        compute,
        memory_bandwidth,
        (cast(str, compute_document["datatype"]), cast(str, compute_document["output_datatype"])),
    )
    return VerifiedRoofProbeReport(
        artifact,
        session_id,
        binding,
        measurement_binding_sha256,
        compute,
        memory_bandwidth,
        roofs,
    )


def _verify_execution_binding(document: JsonObject, root: Path) -> RoofProbeExecutionBinding:
    executable = _verify_executable(object_field(document, "executable"), root)
    device = _device(object_field(document, "device"))
    runtime = _runtime(object_field(document, "runtime"))
    source = verified_probe_source(root, document.get("source"), "rocm")
    expected_sha256 = _binding_sha256(executable, device, runtime, source_json(source))
    reported_sha256 = cast(str, document["sha256"])
    if reported_sha256 != expected_sha256:
        raise ConfigurationError("roof-probe execution binding digest disagrees with its identity")
    return RoofProbeExecutionBinding(reported_sha256, executable, device, runtime)


def _verify_executable(document: JsonObject, root: Path) -> RoofProbeExecutable:
    executed_relative = canonical_repository_relative_text(
        cast(str, document["executed_repository_relative_path"]),
        "roof-probe executed path",
    )
    evidence_relative = canonical_repository_relative_text(
        cast(str, document["evidence_repository_relative_path"]),
        "roof-probe executable evidence path",
    )
    evidence_parts = PurePosixPath(evidence_relative).parts
    candidate = root.joinpath(*evidence_parts)
    resolved = candidate.resolve()
    if (
        resolved != candidate.absolute()
        or not resolved.is_relative_to(root)
        or not resolved.is_file()
    ):
        raise ConfigurationError(
            "roof-probe executable evidence is missing, linked, or outside the repository"
        )
    if resolved.name != document["sha256"]:
        raise ConfigurationError("roof-probe executable evidence filename must equal its SHA-256")
    observed_bytes = resolved.read_bytes()
    byte_count = unsigned_64(cast(str, document["byte_count"]), "executable byte count")
    if len(observed_bytes) != byte_count:
        raise ConfigurationError(
            "roof-probe executable evidence byte count disagrees with bound bytes"
        )
    sha256 = hashlib.sha256(observed_bytes).hexdigest()
    if sha256 != document["sha256"]:
        raise ConfigurationError(
            "roof-probe executable evidence SHA-256 disagrees with bound bytes"
        )
    return RoofProbeExecutable(
        resolved,
        executed_relative,
        evidence_relative,
        Sha256Digest(sha256),
        ByteCount(byte_count),
    )


def _device(document: JsonObject) -> RoofProbeDevice:
    return RoofProbeDevice(
        ordinal=cast(int, document["ordinal"]),
        name=identity_text(document, "name", "roof-probe"),
        architecture=identity_text(document, "architecture", "roof-probe"),
        pci_bus_id=identity_text(document, "pci_bus_id", "roof-probe"),
        total_global_memory_bytes=unsigned_64(
            cast(str, document["total_global_memory_bytes"]), "device memory byte count"
        ),
        l2_cache_bytes=positive_uint64_field(document, "l2_cache_bytes"),
    )


def _runtime(document: JsonObject) -> RoofProbeRuntime:
    return RoofProbeRuntime(
        hip_runtime_version=positive_uint64_field(document, "hip_runtime_version"),
        hip_driver_version=positive_uint64_field(document, "hip_driver_version"),
        rocblas_version=identity_text(document, "rocblas_version", "roof-probe"),
        compiler_id=identity_text(document, "compiler_id", "roof-probe"),
        compiler_version=identity_text(document, "compiler_version", "roof-probe"),
        build_type=identity_text(document, "build_type", "roof-probe"),
        kernel_release=identity_text(document, "kernel_release", "roof-probe"),
        byte_order=identity_text(document, "byte_order", "roof-probe"),
        hip_library=_loaded_library(object_field(document, "hip_library")),
        rocblas_library=_loaded_library(object_field(document, "rocblas_library")),
    )


def _loaded_library(document: JsonObject) -> tuple[str, str, int]:
    path = Path(identity_text(document, "loaded_absolute_path", "roof-probe"))
    if not path.is_absolute() or path.resolve() != path or not path.is_file():
        raise ConfigurationError("ROCm runtime library is linked, missing or not canonical")
    count, digest = verify_file_bytes(document, path, "actual loaded ROCm runtime library")
    return str(path), digest, count


def _binding_sha256(
    executable: RoofProbeExecutable,
    device: RoofProbeDevice,
    runtime: RoofProbeRuntime,
    source: str,
) -> str:
    fields = (
        _BINDING_DOMAIN,
        executable.executed_repository_relative_path,
        executable.evidence_repository_relative_path,
        executable.sha256,
        str(executable.byte_count),
        str(device.ordinal),
        device.name,
        device.architecture,
        device.pci_bus_id,
        str(device.total_global_memory_bytes),
        str(device.l2_cache_bytes),
        str(runtime.hip_runtime_version),
        str(runtime.hip_driver_version),
        runtime.rocblas_version,
        runtime.compiler_id,
        runtime.compiler_version,
        runtime.build_type,
        runtime.kernel_release,
        runtime.byte_order,
        *(
            str(value)
            for library in (runtime.hip_library, runtime.rocblas_library)
            for value in library
        ),
        source,
    )
    return nul_delimited_sha256(fields)


def _verify_measurement_binding(context: _MeasurementBindingContext) -> str:
    dimensions = object_field(context.compute_document, "dimensions")
    buffer_bytes = positive_uint64_field(context.bandwidth_document, "buffer_bytes")
    if context.compute.warmup_iterations != context.bandwidth.warmup_iterations:
        raise ConfigurationError("compute and bandwidth probes must use one warmup policy")
    if len(context.compute.durations_nanoseconds) != len(context.bandwidth.durations_nanoseconds):
        raise ConfigurationError("compute and bandwidth probes must use one sample-count policy")
    fields = (
        _MEASUREMENT_BINDING_DOMAIN,
        context.session_id,
        context.execution_binding_sha256,
        cast(str, dimensions["rows"]),
        cast(str, dimensions["columns"]),
        cast(str, dimensions["contraction"]),
        str(context.compute.warmup_iterations),
        str(context.compute.iterations_per_sample),
        str(len(context.compute.durations_nanoseconds)),
        str(buffer_bytes),
        str(context.bandwidth.warmup_iterations),
        str(context.bandwidth.iterations_per_sample),
        str(len(context.bandwidth.durations_nanoseconds)),
        cast(str, context.compute_document["datatype"]),
        cast(str, context.compute_document["accumulation_datatype"]),
        cast(str, context.compute_document["output_datatype"]),
    )
    expected_sha256 = nul_delimited_sha256(fields)
    binding_document = object_field(context.report, "measurement_binding")
    if binding_document["sha256"] != expected_sha256:
        raise ConfigurationError("roof-probe measurement binding disagrees with its settings")
    for probe_document in (context.compute_document, context.bandwidth_document):
        if probe_document["measurement_binding_sha256"] != expected_sha256:
            raise ConfigurationError(
                "roof probe does not bind the authenticated measurement settings"
            )
    return expected_sha256


def _verify_compute_probe(document: JsonObject, byte_order: str) -> VerifiedRawRoofSamples:
    dimensions = object_field(document, "dimensions")
    rows = positive_uint64_field(dimensions, "rows")
    columns = positive_uint64_field(dimensions, "columns")
    contraction = positive_uint64_field(dimensions, "contraction")
    if not _MINIMUM_WITNESS_CONTRACTION_TERMS <= contraction <= (1 << 24):
        raise ConfigurationError(
            "SGEMM correctness witness requires at least two contraction terms"
        )
    expected_operations = checked_product(2, rows, columns, contraction, label="roof-probe")
    reported_operations = positive_uint64_field(document, "operations_per_iteration")
    if reported_operations != expected_operations:
        raise ConfigurationError(
            "SGEMM operation count must equal exactly 2*rows*columns*contraction"
        )
    samples = verify_raw_samples(
        object_field(document, "raw_samples"), expected_operations, "compute"
    )
    witness = object_field(document, "correctness_witness")
    if document["datatype"] == "fp32" and document["output_datatype"] != "fp32":
        raise ConfigurationError("FP32 GEMM cannot be relabelled as a BF16-output probe")
    expected = uniform_output_sha256(
        float(contraction),
        checked_product(rows, columns, label="roof-probe"),
        cast(str, document["output_datatype"]),
        byte_order,
    )
    require_full_witness(witness, expected, len(samples.durations_nanoseconds))
    return samples


def _verify_bandwidth_probe(document: JsonObject, l2_cache_bytes: int) -> VerifiedRawRoofSamples:
    buffer_bytes = positive_uint64_field(document, "buffer_bytes")
    # contract: same four-cache working-set floor as CPU, counting both disjoint buffers.
    if checked_product(2, buffer_bytes, label="roof-probe") < checked_product(
        4, l2_cache_bytes, label="roof-probe"
    ):
        raise ConfigurationError("GPU copy working set is smaller than four times queried L2")
    read_bytes = positive_uint64_field(document, "read_bytes_per_iteration")
    written_bytes = positive_uint64_field(document, "written_bytes_per_iteration")
    transferred_bytes = positive_uint64_field(document, "transferred_bytes_per_iteration")
    if read_bytes != buffer_bytes or written_bytes != buffer_bytes:
        raise ConfigurationError("device-copy traffic must count one full read and one full write")
    if transferred_bytes != checked_product(2, buffer_bytes, label="roof-probe"):
        raise ConfigurationError(
            "device-copy transferred bytes must equal read bytes plus written bytes"
        )
    samples = verify_raw_samples(
        object_field(document, "raw_samples"), transferred_bytes, "memory-bandwidth"
    )
    witness = object_field(document, "correctness_witness")
    require_full_witness(
        witness, uniform_copy_sha256(buffer_bytes), len(samples.durations_nanoseconds)
    )
    return samples


def _generic_roofs(
    session_id: str,
    binding: RoofProbeExecutionBinding,
    compute: VerifiedRawRoofSamples,
    bandwidth: VerifiedRawRoofSamples,
    formats: tuple[str, str],
) -> MeasuredMachineRoofs:
    device = binding.device.roofline_identity
    compute_evidence = RoofProbeEvidence(
        RoofEvidenceKind.EXECUTED_PROBE,
        f"rocm-rocblas-{formats[0]}-{formats[1]}-gemm-v2",
        binding.executable.sha256,
        device,
        compute.rates_per_second,
    )
    bandwidth_evidence = RoofProbeEvidence(
        RoofEvidenceKind.EXECUTED_PROBE,
        "rocm-device-copy-bandwidth-v1",
        binding.executable.sha256,
        device,
        bandwidth.rates_per_second,
    )
    return MeasuredMachineRoofs(session_id, compute_evidence, bandwidth_evidence)


__all__ = ["load_verified_roof_probe_report"]
