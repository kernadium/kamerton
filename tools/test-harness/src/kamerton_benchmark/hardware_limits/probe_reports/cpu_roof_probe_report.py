"""Neutral authentication and recomputation of executed Linux CPU roof reports."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, JsonValue, SchemaName, SchemaRepository
from .common import (
    checked_product,
    object_field,
    positive_native_int,
    positive_uint64_field,
    require_probe_binding,
    resolve_repository_root,
)
from .cpu_roof_probe_binding import (
    MEASUREMENT_BINDING_DOMAIN,
    VerifiedCpuMachineState,
    nul_delimited_sha256,
    require_stable_machine_policy,
    state_binding_fields,
    verify_execution_binding,
    verify_machine_state,
)
from .cpu_roof_probe_fitness import fitness_binding_fields, verify_fitness
from .cpu_roof_probe_types import (
    CpuRoofExecutionBinding,
    VerifiedCpuRoofFitness,
    VerifiedCpuRoofProbeReport,
)
from .output_witness import uniform_output_sha256
from .roof_probe_types import VerifiedRawRoofSamples
from .roofline import MeasuredMachineRoofs, RoofEvidenceKind, RoofProbeEvidence
from .sample_series import verify_raw_samples

# contract: retained CPU roof policy requires both copy buffers to cover four queried LLCs.
_MINIMUM_DRAM_WORKING_SET_TO_LLC_RATIO = 4
# derived: binary32 significand width limits the exact dense-ones contraction witness.
_MAXIMUM_EXACT_FP32_INTEGER = 1 << 24
# derived: bounded digest streaming chunk, unrelated to measured cache capacity.
_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class _MeasurementBindingContext:
    report: JsonObject
    session_id: str
    binding: CpuRoofExecutionBinding
    before: VerifiedCpuMachineState
    after: VerifiedCpuMachineState
    fitness: VerifiedCpuRoofFitness
    compute_document: JsonObject
    bandwidth_document: JsonObject
    compute: VerifiedRawRoofSamples
    bandwidth: VerifiedRawRoofSamples


def load_verified_cpu_roof_probe_report(
    report_path: str | Path,
    *,
    repository_root: str | Path | None = None,
    schema_repository: SchemaRepository | None = None,
) -> VerifiedCpuRoofProbeReport:
    """Load one report and independently verify every CPU evidence boundary."""

    repository = schema_repository or SchemaRepository.project_default()
    artifact = repository.load_validated_artifact(
        SchemaName.CPU_ROOF_PROBE_REPORT,
        report_path,
    )
    root = resolve_repository_root(repository_root, "CPU-roof")
    binding = verify_execution_binding(object_field(artifact.document, "execution_binding"), root)
    state_document = object_field(artifact.document, "machine_state")
    before = verify_machine_state(
        object_field(state_document, "before"),
        binding.cpu.selected_cpu_list,
        binding.cpu.selected_cpus,
    )
    after = verify_machine_state(
        object_field(state_document, "after"),
        binding.cpu.selected_cpu_list,
        binding.cpu.selected_cpus,
    )
    require_stable_machine_policy(before, after)
    fitness = verify_fitness(object_field(artifact.document, "fitness"))
    compute_document = object_field(artifact.document, "compute")
    bandwidth_document = object_field(artifact.document, "memory_bandwidth")
    require_probe_binding(compute_document, binding.sha256, "CPU roof probe")
    require_probe_binding(bandwidth_document, binding.sha256, "CPU roof probe")
    compute = _verify_compute(compute_document, binding)
    bandwidth = _verify_bandwidth(bandwidth_document, binding)
    session_id = cast(str, artifact.document["session_id"])
    measurement_sha256 = _verify_measurement_binding(
        _MeasurementBindingContext(
            artifact.document,
            session_id,
            binding,
            before,
            after,
            fitness,
            compute_document,
            bandwidth_document,
            compute,
            bandwidth,
        )
    )
    roofs = _generic_roofs(
        session_id, binding, compute, bandwidth, cast(str, compute_document["datatype"])
    )
    return VerifiedCpuRoofProbeReport(
        artifact,
        session_id,
        binding,
        measurement_sha256,
        fitness,
        compute,
        bandwidth,
        roofs,
        before.load_average_1m,
        after.load_average_1m,
    )


def _verify_compute(
    document: JsonObject,
    binding: CpuRoofExecutionBinding,
) -> VerifiedRawRoofSamples:
    dimensions = object_field(document, "dimensions")
    rows = positive_uint64_field(dimensions, "rows")
    columns = positive_uint64_field(dimensions, "columns")
    contraction = positive_uint64_field(dimensions, "contraction")
    if contraction > _MAXIMUM_EXACT_FP32_INTEGER:
        raise ConfigurationError("CPU SGEMM witness exceeds exact fp32 integer range")
    operations = checked_product(2, rows, columns, contraction, label="CPU-roof")
    if positive_uint64_field(document, "operations_per_iteration") != operations:
        raise ConfigurationError("CPU SGEMM operation count must equal exactly 2*M*N*K")
    if positive_native_int(document, "thread_count") != binding.thread_count:
        raise ConfigurationError("CPU compute thread count disagrees with execution binding")
    samples = verify_raw_samples(object_field(document, "raw_samples"), operations, "CPU compute")
    witness = object_field(document, "correctness_witness")
    expected_value = float(cast(int | float, witness["expected_value"]))
    if expected_value != float(contraction):
        raise ConfigurationError("CPU SGEMM witness value must equal contraction length")
    observed_values = tuple(
        float(value) for value in cast(list[int | float], witness["observed_values"])
    )
    observed_hashes = tuple(cast(list[str], witness["observed_output_sha256"]))
    sample_count = len(samples.durations_nanoseconds)
    if len(observed_values) != sample_count or len(observed_hashes) != sample_count:
        raise ConfigurationError("CPU SGEMM witness must cover every measured sample")
    if any(value != expected_value for value in observed_values):
        raise ConfigurationError("CPU SGEMM observed value disagrees with exact witness")
    expected_sha256 = _uniform_fp32_sha256(
        expected_value,
        checked_product(rows, columns, label="CPU-roof"),
        binding.byte_order,
    )
    if witness["expected_output_sha256"] != expected_sha256 or any(
        digest != expected_sha256 for digest in observed_hashes
    ):
        raise ConfigurationError("CPU SGEMM full-output SHA-256 witness disagrees")
    if witness["validated_sample_count"] != sample_count:
        raise ConfigurationError("CPU SGEMM validated sample count disagrees")
    return samples


def _verify_bandwidth(
    document: JsonObject,
    binding: CpuRoofExecutionBinding,
) -> VerifiedRawRoofSamples:
    buffer_bytes = positive_uint64_field(document, "buffer_bytes")
    working_set = positive_uint64_field(document, "working_set_bytes")
    cache_bytes = positive_uint64_field(document, "aggregate_last_level_cache_bytes")
    if cache_bytes != binding.cpu.aggregate_last_level_cache_bytes:
        raise ConfigurationError("CPU bandwidth LLC capacity disagrees with execution binding")
    if working_set != checked_product(2, buffer_bytes, label="CPU-roof"):
        raise ConfigurationError("CPU bandwidth working set must equal both disjoint buffers")
    if working_set < checked_product(
        _MINIMUM_DRAM_WORKING_SET_TO_LLC_RATIO, cache_bytes, label="CPU-roof"
    ):
        raise ConfigurationError("CPU DRAM roof working set is smaller than four times LLC")
    read_bytes = positive_uint64_field(document, "read_bytes_per_iteration")
    written_bytes = positive_uint64_field(document, "written_bytes_per_iteration")
    transferred = positive_uint64_field(document, "transferred_bytes_per_iteration")
    if read_bytes != buffer_bytes or written_bytes != buffer_bytes:
        raise ConfigurationError("CPU copy traffic must count one full read and one full write")
    if transferred != checked_product(2, buffer_bytes, label="CPU-roof"):
        raise ConfigurationError("CPU copy transferred bytes must equal read plus write")
    if positive_native_int(document, "thread_count") != binding.thread_count:
        raise ConfigurationError("CPU bandwidth thread count disagrees with execution binding")
    samples = verify_raw_samples(
        object_field(document, "raw_samples"), transferred, "CPU bandwidth"
    )
    _verify_bandwidth_witness(
        object_field(document, "correctness_witness"),
        buffer_bytes,
        len(samples.durations_nanoseconds),
    )
    return samples


def _verify_bandwidth_witness(document: JsonObject, buffer_bytes: int, sample_count: int) -> None:
    offsets = tuple(int(value) for value in cast(list[str], document["poison_offsets"]))
    expected_offsets = (0, buffer_bytes // 2, buffer_bytes - 1)
    if offsets != expected_offsets:
        raise ConfigurationError(
            "CPU copy poison offsets must cover first, middle, and final bytes"
        )
    expected_boundaries = tuple(_source_byte(offset) for offset in offsets)
    reported_boundaries = tuple(cast(list[int], document["expected_boundary_bytes"]))
    poison_bytes = tuple(cast(list[int], document["poison_bytes"]))
    if reported_boundaries != expected_boundaries:
        raise ConfigurationError("CPU copy expected boundary bytes disagree with source pattern")
    if poison_bytes != tuple(value ^ 0xFF for value in expected_boundaries):
        raise ConfigurationError("CPU copy poison bytes are not complements of source bytes")
    observed_boundaries = tuple(
        tuple(cast(list[int], value))
        for value in cast(list[JsonValue], document["observed_boundary_bytes"])
    )
    observed_hashes = tuple(cast(list[str], document["observed_destination_sha256"]))
    if len(observed_boundaries) != sample_count or len(observed_hashes) != sample_count:
        raise ConfigurationError("CPU copy witness must cover every measured sample")
    if any(values != expected_boundaries for values in observed_boundaries):
        raise ConfigurationError("CPU copy boundary witness disagrees with source")
    source_sha256 = _source_sha256(buffer_bytes)
    if document["source_sha256"] != source_sha256 or any(
        digest != source_sha256 for digest in observed_hashes
    ):
        raise ConfigurationError("CPU copy full-buffer SHA-256 witness disagrees")
    if document["validated_sample_count"] != sample_count:
        raise ConfigurationError("CPU copy validated sample count disagrees")


def _verify_measurement_binding(context: _MeasurementBindingContext) -> str:
    dimensions = object_field(context.compute_document, "dimensions")
    if context.compute.warmup_iterations != context.bandwidth.warmup_iterations:
        raise ConfigurationError("CPU roof probes must use one warmup policy")
    if len(context.compute.durations_nanoseconds) != len(context.bandwidth.durations_nanoseconds):
        raise ConfigurationError("CPU roof probes must use one sample-count policy")
    fields = (
        MEASUREMENT_BINDING_DOMAIN,
        context.session_id,
        context.binding.sha256,
        str(context.binding.thread_count),
        context.binding.cpu.selected_cpu_list,
        cast(str, dimensions["rows"]),
        cast(str, dimensions["columns"]),
        cast(str, dimensions["contraction"]),
        str(context.compute.warmup_iterations),
        str(context.compute.iterations_per_sample),
        str(len(context.compute.durations_nanoseconds)),
        cast(str, context.bandwidth_document["buffer_bytes"]),
        str(context.bandwidth.warmup_iterations),
        str(context.bandwidth.iterations_per_sample),
        str(len(context.bandwidth.durations_nanoseconds)),
        cast(str, context.compute_document["datatype"]),
        cast(str, context.compute_document["accumulation_datatype"]),
        cast(str, context.compute_document["output_datatype"]),
        *state_binding_fields(context.before),
        *state_binding_fields(context.after),
        *fitness_binding_fields(context.fitness),
    )
    expected_sha256 = nul_delimited_sha256(fields)
    reported_sha256 = cast(str, object_field(context.report, "measurement_binding")["sha256"])
    if reported_sha256 != expected_sha256:
        raise ConfigurationError("CPU-roof measurement binding disagrees with settings and state")
    for probe in (context.compute_document, context.bandwidth_document):
        if probe["measurement_binding_sha256"] != expected_sha256:
            raise ConfigurationError("CPU roof probe omits authenticated measurement settings")
    return expected_sha256


def _uniform_fp32_sha256(value: float, element_count: int, byte_order: str) -> str:
    if byte_order not in {"little", "big"}:
        raise ConfigurationError("CPU output witness byte order is unsupported")
    return uniform_output_sha256(value, element_count, "fp32", byte_order)


def _source_sha256(byte_count: int) -> str:
    pattern = bytes(_source_byte(index) for index in range(COPY_WITNESS_BYTE_MASK + 1))
    chunk = pattern * (_HASH_CHUNK_BYTES // len(pattern))
    digest = hashlib.sha256()
    remaining = byte_count
    while remaining >= len(chunk):
        digest.update(chunk)
        remaining -= len(chunk)
    digest.update((pattern * ((remaining + len(pattern) - 1) // len(pattern)))[:remaining])
    return digest.hexdigest()


# contract: native copy witness byte pattern; changing it changes every expected source digest.
COPY_WITNESS_MULTIPLIER = 131
COPY_WITNESS_INCREMENT = 17
COPY_WITNESS_BYTE_MASK = 0xFF


def _source_byte(offset: int) -> int:
    return (offset * COPY_WITNESS_MULTIPLIER + COPY_WITNESS_INCREMENT) & COPY_WITNESS_BYTE_MASK


def _generic_roofs(
    session_id: str,
    binding: CpuRoofExecutionBinding,
    compute: VerifiedRawRoofSamples,
    bandwidth: VerifiedRawRoofSamples,
    operand_format: str,
) -> MeasuredMachineRoofs:
    device = binding.cpu.roofline_identity
    return MeasuredMachineRoofs(
        session_id,
        RoofProbeEvidence(
            RoofEvidenceKind.EXECUTED_PROBE,
            f"cpu-openblas-{operand_format}-fp32-gemm-v2",
            binding.executable.sha256,
            device,
            compute.rates_per_second,
        ),
        RoofProbeEvidence(
            RoofEvidenceKind.EXECUTED_PROBE,
            "cpu-openmp-disjoint-copy-dram-v1",
            binding.executable.sha256,
            device,
            bandwidth.rates_per_second,
        ),
    )


__all__ = ["load_verified_cpu_roof_probe_report"]
