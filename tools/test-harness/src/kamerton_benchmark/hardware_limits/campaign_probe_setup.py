"""Ladder constants, per-device plan binding, and rung planning for campaign probes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from .campaign_probe_build import (
    CPU_ACQUIRE_BUILD_DIR,
    ROCM_ACQUIRE_BUILD_DIR,
    ROCM_TOOLCHAIN_RELATIVE_PATH,
    CommandRunner,
    DeviceTarget,
    ProbeBuildResult,
    default_command_runner,
    ensure_probe_binaries,
)
from .campaign_probe_state import RungExpectation
from .host_discovery import (
    discover_blas_library,
    discover_cpu_temperature_sensor,
    discover_gpu_pci_bus_id,
    discover_online_cpus,
)
from .work_model.model_types import FloatFormat

CPU_LADDER: tuple[int, ...] = (1024, 2048, 4096)
GPU_LADDER: tuple[int, ...] = (2048, 4096, 8192)
GPU_FORMATS: tuple[tuple[str, FloatFormat, FloatFormat], ...] = (
    ("fp32", "fp32", "fp32"),
    ("bf16-fp32", "bf16", "fp32"),
    ("bf16-bf16", "bf16", "bf16"),
)
COPY_BYTES = "268435456"
_COPY_BYTES_INT = int(COPY_BYTES)
_GPU_FORMAT_TUPLE_LEN = 3


@dataclass(frozen=True, slots=True)
class ProbeRungSpec:
    """One planned CPU or GPU library-reference probe rung."""

    rung_id: str
    device: Literal["CPU", "GPU"]
    target: DeviceTarget
    tag: str
    native_arguments: tuple[str, ...]
    gpu_pci_bus_id: str | None
    expectation: RungExpectation
    executable: Path | None = None


@dataclass(frozen=True, slots=True)
class CampaignProbeOptions:
    """Execution controls for campaign hardware-limit probe orchestration."""

    selected_devices: frozenset[DeviceTarget]
    common_lock: Path
    gpu_lock: Path | None = None
    gpu_device_path: Path | None = None
    blas_library: Path | None = None
    sys_root: Path = Path("/sys")
    max_retries: int = 2
    build_parallelism: int = 4


@dataclass(frozen=True, slots=True)
class _CpuHostInputs:
    evidence_root: Path
    blas_library: Path
    cpus: str
    threads: int
    temperature_sensor: Path


def _cpu_rung_arguments(size: int, inputs: _CpuHostInputs) -> tuple[str, ...]:
    return (
        "--session",
        f"final-cpu-fp32-{size}",
        "--evidence-root",
        str(inputs.evidence_root),
        "--blas-library",
        str(inputs.blas_library),
        "--cpus",
        inputs.cpus,
        "--threads",
        str(inputs.threads),
        "--temperature-sensor",
        str(inputs.temperature_sensor),
        "--warmup",
        "3",
        "--samples",
        "16",
        "--compute-iterations",
        "4",
        "--bandwidth-iterations",
        "8",
        "--matrix-rows",
        str(size),
        "--matrix-columns",
        str(size),
        "--matrix-contraction",
        str(size),
        "--buffer-bytes",
        COPY_BYTES,
        "--operand-format",
        "fp32",
    )


def _gpu_rung_arguments(
    tag: str, operand: str, output: str, size: int, evidence_root: Path
) -> tuple[str, ...]:
    return (
        "--session-id",
        f"final-gpu-{tag}-{size}",
        "--evidence-root",
        str(evidence_root),
        "--device",
        "0",
        "--samples",
        "16",
        "--warmup-iterations",
        "3",
        "--compute-iterations",
        "4",
        "--bandwidth-iterations",
        "16",
        "--compute-rows",
        str(size),
        "--compute-columns",
        str(size),
        "--compute-contraction",
        str(size),
        "--bandwidth-bytes",
        COPY_BYTES,
        "--operand-format",
        operand,
        "--output-format",
        output,
    )


def _plan_cpu_rungs(
    workspace: Path,
    options: CampaignProbeOptions,
    blas_search_paths: Sequence[Path],
) -> tuple[list[ProbeRungSpec], JsonObject | None, str | None]:
    online = discover_online_cpus(options.sys_root)
    if online is None:
        return [], None, "online_cpus_unavailable"
    temp_sensor = discover_cpu_temperature_sensor(options.sys_root)
    if temp_sensor is None:
        return [], None, "cpu_temperature_sensor_unavailable"
    blas_path = discover_blas_library(
        explicit_path=options.blas_library, search_paths=blas_search_paths
    )
    if blas_path is None:
        return [], None, "blas_library_unavailable"
    resolved_blas = blas_path.resolve(strict=True)
    resolved_sensor = temp_sensor.resolve(strict=True)
    cpus_text, thread_count = online
    host_inputs = _CpuHostInputs(
        evidence_root=workspace / "evidence",
        blas_library=resolved_blas,
        cpus=cpus_text,
        threads=thread_count,
        temperature_sensor=resolved_sensor,
    )
    device_plan: JsonObject = {
        "blas_library": str(resolved_blas),
        "cpus": cpus_text,
        "threads": thread_count,
        "temperature_sensor": str(resolved_sensor),
        "ladder": list(CPU_LADDER),
        "copy_bytes": COPY_BYTES,
        "operand_format": "fp32",
        "warmup": 3,
        "samples": 16,
        "compute_iterations": 4,
        "bandwidth_iterations": 8,
    }
    rungs = [
        ProbeRungSpec(
            rung_id=f"cpu-fp32-{size}",
            device="CPU",
            target="cpu",
            tag=f"fp32-{size}",
            native_arguments=_cpu_rung_arguments(size, host_inputs),
            gpu_pci_bus_id=None,
            expectation=RungExpectation(
                rung_id=f"cpu-fp32-{size}",
                device="CPU",
                target="cpu",
                matrix_shape=(size, size, size),
                operand_format="fp32",
                output_format="fp32",
                buffer_bytes=_COPY_BYTES_INT,
            ),
        )
        for size in CPU_LADDER
    ]
    return rungs, device_plan, None


def _plan_gpu_rungs(
    workspace: Path,
    options: CampaignProbeOptions,
) -> tuple[list[ProbeRungSpec], JsonObject | None, str | None]:
    pci_bus_id = discover_gpu_pci_bus_id(options.sys_root, gpu_device_path=options.gpu_device_path)
    if pci_bus_id is None:
        return [], None, "gpu_pci_bus_id_unavailable"
    evidence_root = workspace / "evidence"
    device_plan: JsonObject = {
        "gpu_pci_bus_id": pci_bus_id.casefold(),
        "ladder": list(GPU_LADDER),
        "formats": [list(fmt) for fmt in GPU_FORMATS],
        "copy_bytes": COPY_BYTES,
        "device_ordinal": 0,
        "warmup_iterations": 3,
        "samples": 16,
        "compute_iterations": 4,
        "bandwidth_iterations": 16,
    }
    rungs = [
        ProbeRungSpec(
            rung_id=f"gpu-{tag}-{size}",
            device="GPU",
            target="gpu",
            tag=f"{tag}-{size}",
            native_arguments=_gpu_rung_arguments(tag, operand, output, size, evidence_root),
            gpu_pci_bus_id=pci_bus_id,
            expectation=RungExpectation(
                rung_id=f"gpu-{tag}-{size}",
                device="GPU",
                target="gpu",
                matrix_shape=(size, size, size),
                operand_format=operand,
                output_format=output,
                buffer_bytes=_COPY_BYTES_INT,
                gpu_pci_bus_id=pci_bus_id,
            ),
        )
        for tag, operand, output in GPU_FORMATS
        for size in GPU_LADDER
    ]
    return rungs, device_plan, None


def plan_selected_rungs(
    workspace: Path,
    options: CampaignProbeOptions,
    blas_search_paths: Sequence[Path],
) -> tuple[list[ProbeRungSpec], dict[str, JsonObject], dict[str, str]]:
    """Plan logical rungs and device plan bindings from host discovery before building binaries."""
    planned: list[ProbeRungSpec] = []
    device_plans: dict[str, JsonObject] = {}
    unavailable: dict[str, str] = {}
    if "cpu" in options.selected_devices:
        cpu_rungs, cpu_plan, cpu_reason = _plan_cpu_rungs(workspace, options, blas_search_paths)
        if cpu_reason is not None or cpu_plan is None:
            unavailable["CPU"] = cpu_reason or "cpu_discovery_unavailable"
        else:
            planned.extend(cpu_rungs)
            device_plans["CPU"] = cpu_plan
    if "gpu" in options.selected_devices:
        gpu_rungs, gpu_plan, gpu_reason = _plan_gpu_rungs(workspace, options)
        if gpu_reason is not None or gpu_plan is None:
            unavailable["GPU"] = gpu_reason or "gpu_discovery_unavailable"
        else:
            planned.extend(gpu_rungs)
            device_plans["GPU"] = gpu_plan
    return planned, device_plans, unavailable


def bind_rung_executables(
    rungs: Sequence[ProbeRungSpec],
    builds: dict[str, ProbeBuildResult],
) -> tuple[list[ProbeRungSpec], dict[str, str]]:
    """Bind built probe executables to pending rungs, recording build failures honestly."""
    bound: list[ProbeRungSpec] = []
    failed_builds: dict[str, str] = {}
    for spec in rungs:
        build = builds[spec.target]
        if build.status != "built" or build.executable is None:
            failed_builds[spec.device] = build.reason or f"{spec.target}_probe_build_failed"
            continue
        bound.append(replace(spec, executable=build.executable))
    return bound, failed_builds


def _parse_float_format(value: JsonValue, label: str) -> FloatFormat:
    text = require_string(value, label)
    if text not in {"fp32", "bf16"}:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unsupported {label}: {text!r}")
    return cast(FloatFormat, text)


def expectations_from_device_plans(device_plans: JsonObject) -> dict[str, RungExpectation]:
    """Reconstruct strict per-rung expectations from stored per-device plans in probes-state."""
    expectations: dict[str, RungExpectation] = {}
    if "CPU" in device_plans:
        plan = require_object(device_plans["CPU"], "CPU probe plan")
        copy_bytes = int(require_string(plan.get("copy_bytes"), "CPU copy_bytes"))
        operand_fmt = _parse_float_format(plan.get("operand_format"), "CPU operand_format")
        for raw_size in require_array(plan.get("ladder"), "CPU ladder"):
            size = require_integer(raw_size, 1, 1 << 30, "CPU ladder size")
            rung_id = f"cpu-{operand_fmt}-{size}"
            expectations[rung_id] = RungExpectation(
                rung_id=rung_id,
                device="CPU",
                target="cpu",
                matrix_shape=(size, size, size),
                operand_format=operand_fmt,
                output_format="fp32",
                buffer_bytes=copy_bytes,
            )
    if "GPU" in device_plans:
        plan = require_object(device_plans["GPU"], "GPU probe plan")
        pci_bus_id = require_string(plan.get("gpu_pci_bus_id"), "GPU gpu_pci_bus_id")
        copy_bytes = int(require_string(plan.get("copy_bytes"), "GPU copy_bytes"))
        ladder = [
            require_integer(raw_size, 1, 1 << 30, "GPU ladder size")
            for raw_size in require_array(plan.get("ladder"), "GPU ladder")
        ]
        for raw_fmt in require_array(plan.get("formats"), "GPU formats"):
            row = require_array(raw_fmt, "GPU format tuple")
            if len(row) != _GPU_FORMAT_TUPLE_LEN:
                raise BenchmarkError("BENCH_HARDWARE_LIMIT", "GPU format entry must have 3 fields")
            tag = require_string(row[0], "GPU format tag")
            op_fmt = _parse_float_format(row[1], "GPU operand format")
            out_fmt = _parse_float_format(row[2], "GPU output format")
            for size in ladder:
                rung_id = f"gpu-{tag}-{size}"
                expectations[rung_id] = RungExpectation(
                    rung_id=rung_id,
                    device="GPU",
                    target="gpu",
                    matrix_shape=(size, size, size),
                    operand_format=op_fmt,
                    output_format=out_fmt,
                    buffer_bytes=copy_bytes,
                    gpu_pci_bus_id=pci_bus_id,
                )
    return expectations


__all__ = [
    "COPY_BYTES",
    "CPU_ACQUIRE_BUILD_DIR",
    "CPU_LADDER",
    "GPU_FORMATS",
    "GPU_LADDER",
    "ROCM_ACQUIRE_BUILD_DIR",
    "ROCM_TOOLCHAIN_RELATIVE_PATH",
    "CampaignProbeOptions",
    "CommandRunner",
    "DeviceTarget",
    "ProbeBuildResult",
    "ProbeRungSpec",
    "bind_rung_executables",
    "default_command_runner",
    "ensure_probe_binaries",
    "expectations_from_device_plans",
    "plan_selected_rungs",
]
