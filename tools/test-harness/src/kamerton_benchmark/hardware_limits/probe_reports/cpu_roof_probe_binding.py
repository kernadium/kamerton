"""Identity, topology, state, and digest checks for Linux CPU-roof evidence."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, JsonValue
from .common import (
    as_json_object,
    identity_text,
    object_field,
    positive_native_int,
    positive_uint64_field,
)
from .cpu_roof_probe_files import verify_executable_evidence, verify_retained_file
from .cpu_roof_probe_types import CpuRoofExecutionBinding, CpuRoofFileIdentity, CpuRoofIdentity
from .native_source import source_json, verified_probe_source

EXECUTION_BINDING_DOMAIN = "kamerton-linux-cpu-roof-execution-binding-v1"
MEASUREMENT_BINDING_DOMAIN = "kamerton-diagnostic-cpu-measurement-binding-v1"


@dataclass(frozen=True, slots=True)
class VerifiedCpuFrequencyState:
    """One selected CPU's before/after frequency-policy observation."""

    cpu: int
    governor: str
    energy_performance_preference: str
    scaling_min_frequency_khz: int
    scaling_max_frequency_khz: int
    scaling_current_frequency_khz: int


@dataclass(frozen=True, slots=True)
class VerifiedCpuMachineState:
    """Canonical affinity and frequency-policy snapshot."""

    process_affinity_cpu_list: str
    load_average_1m: float
    frequencies: tuple[VerifiedCpuFrequencyState, ...]


@dataclass(frozen=True, slots=True)
class _VerifiedRuntimeContext:
    document: JsonObject
    blas_library: CpuRoofFileIdentity
    openmp_library: CpuRoofFileIdentity
    thread_count: int


def verify_execution_binding(
    document: JsonObject,
    repository_root: Path,
) -> CpuRoofExecutionBinding:
    """Authenticate all executable, CPU, build, and loaded-library identity fields."""

    executable_document = object_field(document, "executable")
    executable = verify_executable_evidence(executable_document, repository_root)
    platform = object_field(document, "platform")
    cpu_document = object_field(document, "cpu")
    build = object_field(document, "build")
    cpu = _verify_cpu(cpu_document)
    if identity_text(platform, "machine", "CPU-roof") != cpu.architecture:
        raise ConfigurationError("CPU architecture disagrees with Linux platform identity")
    runtime_context = _verify_runtime(object_field(document, "runtime"), repository_root, cpu)
    runtime = runtime_context.document
    blas_library = runtime_context.blas_library
    openmp_library = runtime_context.openmp_library
    source = verified_probe_source(repository_root, document.get("source"), "cpu")
    thread_count = runtime_context.thread_count
    if cast(str, build["build_type"]) != "Release":
        raise ConfigurationError("measured CPU roof requires a Release producer executable")
    topology = cpu.selected_topology
    fields = (
        EXECUTION_BINDING_DOMAIN,
        executable.executed_repository_relative_path,
        executable.evidence_repository_relative_path,
        executable.sha256,
        str(executable.byte_count),
        identity_text(platform, "operating_system", "CPU-roof"),
        identity_text(platform, "kernel_release", "CPU-roof"),
        identity_text(platform, "machine", "CPU-roof"),
        identity_text(platform, "libc_version", "CPU-roof"),
        identity_text(platform, "byte_order", "CPU-roof"),
        identity_text(cpu_document, "vendor_id", "CPU-roof"),
        identity_text(cpu_document, "model_name", "CPU-roof"),
        identity_text(cpu_document, "architecture", "CPU-roof"),
        identity_text(cpu_document, "online_cpu_list", "CPU-roof"),
        identity_text(cpu_document, "allowed_cpu_list", "CPU-roof"),
        identity_text(cpu_document, "selected_cpu_list", "CPU-roof"),
        str(len(topology)),
        cast(str, cpu_document["online_logical_cpu_count"]),
        cast(str, cpu_document["selected_logical_cpu_count"]),
        cast(str, cpu_document["selected_physical_core_count"]),
        cast(str, cpu_document["selected_socket_count"]),
        identity_text(cpu_document, "numa_node_list", "CPU-roof"),
        cast(str, cpu_document["numa_node_count"]),
        cast(str, cpu_document["aggregate_last_level_cache_bytes"]),
        identity_text(cpu_document, "isa_flags", "CPU-roof"),
        cast(str, cpu_document["isa_flags_sha256"]),
        identity_text(build, "project_version", "CPU-roof"),
        identity_text(build, "build_type", "CPU-roof"),
        identity_text(build, "compiler_id", "CPU-roof"),
        identity_text(build, "compiler_version", "CPU-roof"),
        cast(str, build["cxx_standard"]),
        cast(str, build["openmp_spec_date"]),
        identity_text(runtime, "blas_implementation", "CPU-roof"),
        identity_text(runtime, "blas_config", "CPU-roof"),
        identity_text(runtime, "blas_core_name", "CPU-roof"),
        identity_text(runtime, "blas_parallel_kind", "CPU-roof"),
        str(thread_count),
        identity_text(runtime, "openmp_proc_bind", "CPU-roof"),
        *(str(value) for entry in topology for value in entry),
        *_file_binding_fields(blas_library),
        *_file_binding_fields(openmp_library),
        source_json(source),
    )
    expected_sha256 = nul_delimited_sha256(fields)
    reported_sha256 = cast(str, document["sha256"])
    if reported_sha256 != expected_sha256:
        raise ConfigurationError("CPU-roof execution binding digest disagrees with its identity")
    return CpuRoofExecutionBinding(
        reported_sha256,
        executable,
        cpu,
        blas_library,
        openmp_library,
        thread_count,
        cast(str, platform["byte_order"]),
    )


def _verify_runtime(
    document: JsonObject,
    repository_root: Path,
    cpu: CpuRoofIdentity,
) -> _VerifiedRuntimeContext:
    if identity_text(document, "openmp_proc_bind", "CPU-roof") != "true":
        raise ConfigurationError("CPU roof requires observed OpenMP thread binding")
    if "USE64BITINT" in identity_text(document, "blas_config", "CPU-roof"):
        raise ConfigurationError("CPU roof requires the actual LP64 CBLAS integer ABI")
    blas_library = verify_retained_file(
        object_field(document, "blas_library"), repository_root, "BLAS library"
    )
    openmp_library = verify_retained_file(
        object_field(document, "openmp_library"), repository_root, "OpenMP library"
    )
    thread_count = positive_native_int(document, "blas_thread_count")
    if thread_count != len(cpu.selected_cpus):
        raise ConfigurationError("CPU-roof BLAS thread count must equal selected CPU count")
    return _VerifiedRuntimeContext(document, blas_library, openmp_library, thread_count)


def verify_machine_state(
    document: JsonObject,
    selected_cpu_list: str,
    selected_cpus: tuple[int, ...],
) -> VerifiedCpuMachineState:
    """Close and reproduce one machine-state snapshot."""

    affinity = cast(str, document["process_affinity_cpu_list"])
    if canonical_cpu_list(affinity) != selected_cpus or affinity != selected_cpu_list:
        raise ConfigurationError("CPU-roof process affinity must equal the selected CPU list")
    load_average = float(cast(int | float, document["load_average_1m"]))
    if not math.isfinite(load_average) or load_average < 0:
        raise ConfigurationError("CPU-roof load average must be finite and nonnegative")
    raw_frequencies = cast(list[JsonValue], document["frequencies"])
    frequencies = tuple(_frequency(as_json_object(value)) for value in raw_frequencies)
    if tuple(frequency.cpu for frequency in frequencies) != selected_cpus:
        raise ConfigurationError("CPU frequency inventory must exactly follow selected CPU order")
    return VerifiedCpuMachineState(affinity, load_average, frequencies)


def require_stable_machine_policy(
    before: VerifiedCpuMachineState,
    after: VerifiedCpuMachineState,
) -> None:
    """Reject affinity, governor, EPP, or configured frequency-bound drift."""

    if before.process_affinity_cpu_list != after.process_affinity_cpu_list:
        raise ConfigurationError("CPU-roof process affinity changed during measurement")
    for earlier, later in zip(before.frequencies, after.frequencies, strict=True):
        stable = (
            earlier.cpu,
            earlier.governor,
            earlier.energy_performance_preference,
            earlier.scaling_min_frequency_khz,
            earlier.scaling_max_frequency_khz,
        ) == (
            later.cpu,
            later.governor,
            later.energy_performance_preference,
            later.scaling_min_frequency_khz,
            later.scaling_max_frequency_khz,
        )
        if not stable:
            raise ConfigurationError("CPU governor, EPP, or frequency bounds changed during probe")


def state_binding_fields(state: VerifiedCpuMachineState) -> tuple[str, ...]:
    """Serialize the producer's stable machine-policy binding fields."""

    fields = [state.process_affinity_cpu_list, format(state.load_average_1m, ".17g")]
    for frequency in state.frequencies:
        fields.extend(
            (
                str(frequency.cpu),
                frequency.governor,
                frequency.energy_performance_preference,
                str(frequency.scaling_min_frequency_khz),
                str(frequency.scaling_max_frequency_khz),
                str(frequency.scaling_current_frequency_khz),
            )
        )
    return tuple(fields)


def nul_delimited_sha256(fields: tuple[str, ...]) -> str:
    """Hash one NUL-delimited, terminal-NUL identity sequence."""

    if any("\0" in field for field in fields):
        raise ConfigurationError("CPU-roof binding fields must not contain NUL")
    serialized = b"\0".join(field.encode("utf-8") for field in fields) + b"\0"
    return hashlib.sha256(serialized).hexdigest()


def _verify_cpu(document: JsonObject) -> CpuRoofIdentity:
    online_text = cast(str, document["online_cpu_list"])
    selected_text = cast(str, document["selected_cpu_list"])
    allowed_text = cast(str, document["allowed_cpu_list"])
    online = canonical_cpu_list(online_text)
    selected = canonical_cpu_list(selected_text)
    if canonical_cpu_list(allowed_text) != selected or allowed_text != selected_text:
        raise ConfigurationError("CPU-roof allowed affinity must equal selected CPU list")
    if not set(selected).issubset(online):
        raise ConfigurationError("selected CPU set must be a subset of online CPUs")
    if positive_uint64_field(document, "online_logical_cpu_count") != len(online):
        raise ConfigurationError("online CPU-list cardinality disagrees with reported count")
    if positive_uint64_field(document, "selected_logical_cpu_count") != len(selected):
        raise ConfigurationError("selected CPU-list cardinality disagrees with reported count")
    physical_cores = positive_uint64_field(document, "selected_physical_core_count")
    sockets = positive_uint64_field(document, "selected_socket_count")
    numa_nodes = positive_uint64_field(document, "numa_node_count")
    numa_node_list = canonical_cpu_list(cast(str, document["numa_node_list"]))
    if len(numa_node_list) != numa_nodes:
        raise ConfigurationError("NUMA node-list cardinality disagrees with reported count")
    topology = tuple(
        (
            cast(int, entry["cpu"]),
            cast(int, entry["core_id"]),
            cast(int, entry["package_id"]),
            cast(int, entry["numa_node_id"]),
        )
        for entry in (
            as_json_object(value) for value in cast(list[JsonValue], document["selected_topology"])
        )
    )
    if tuple(entry[0] for entry in topology) != selected:
        raise ConfigurationError("selected topology must exactly follow the selected CPU list")
    derived_cores = len({(entry[2], entry[1]) for entry in topology})
    derived_sockets = len({entry[2] for entry in topology})
    derived_numa_nodes = len({entry[3] for entry in topology})
    if (
        physical_cores != derived_cores
        or sockets != derived_sockets
        or derived_numa_nodes > numa_nodes
        or any(entry[3] not in numa_node_list for entry in topology)
    ):
        raise ConfigurationError("selected socket/core/logical topology counts are inconsistent")
    flags = identity_text(document, "isa_flags", "CPU-roof")
    if hashlib.sha256(flags.encode()).hexdigest() != document["isa_flags_sha256"]:
        raise ConfigurationError("CPU ISA-flags SHA-256 disagrees with bound flags")
    return CpuRoofIdentity(
        identity_text(document, "vendor_id", "CPU-roof"),
        identity_text(document, "model_name", "CPU-roof"),
        identity_text(document, "architecture", "CPU-roof"),
        online_text,
        selected_text,
        selected,
        topology,
        numa_node_list,
        positive_uint64_field(document, "aggregate_last_level_cache_bytes"),
    )


def canonical_cpu_list(text: str) -> tuple[int, ...]:
    if not text:
        raise ConfigurationError("CPU list must be nonempty")
    cpus: list[int] = []
    for token in text.split(","):
        bounds = token.split("-")
        if len(bounds) not in (1, 2):
            raise ConfigurationError("CPU list has an invalid range")
        first = int(bounds[0])
        last = first if len(bounds) == 1 else int(bounds[1])
        if last < first:
            raise ConfigurationError("CPU list has a descending range")
        cpus.extend(range(first, last + 1))
    if not cpus or cpus != sorted(set(cpus)) or _format_cpu_list(tuple(cpus)) != text:
        raise ConfigurationError("CPU list must be nonempty, unique, ordered, and canonical")
    return tuple(cpus)


def _format_cpu_list(cpus: tuple[int, ...]) -> str:
    ranges: list[str] = []
    start = previous = cpus[0]
    for cpu in cpus[1:]:
        if cpu != previous + 1:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = cpu
        previous = cpu
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _frequency(document: JsonObject) -> VerifiedCpuFrequencyState:
    minimum = positive_uint64_field(document, "scaling_min_frequency_khz")
    maximum = positive_uint64_field(document, "scaling_max_frequency_khz")
    if minimum > maximum:
        raise ConfigurationError("CPU scaling minimum exceeds scaling maximum")
    return VerifiedCpuFrequencyState(
        cast(int, document["cpu"]),
        identity_text(document, "governor", "CPU-roof"),
        identity_text(document, "energy_performance_preference", "CPU-roof"),
        minimum,
        maximum,
        positive_uint64_field(document, "scaling_current_frequency_khz"),
    )


def _file_binding_fields(file: CpuRoofFileIdentity) -> tuple[str, str, str, str]:
    return (
        str(file.loaded_path),
        file.evidence_repository_relative_path,
        file.sha256,
        str(file.byte_count),
    )


__all__ = [
    "MEASUREMENT_BINDING_DOMAIN",
    "VerifiedCpuMachineState",
    "nul_delimited_sha256",
    "require_stable_machine_policy",
    "state_binding_fields",
    "verify_execution_binding",
    "verify_machine_state",
]
