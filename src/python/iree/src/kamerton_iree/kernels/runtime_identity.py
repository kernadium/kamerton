"""Kernel-runtime facts observed by the one actual IREE/HIP runtime owner."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_python_shared.capability.compiler_emission import (
    selected_rocm_file,
    selected_rocm_root,
)

from .errors import TargetIdentityNotObservedError

# Override of the detected HIP compile target, for example to build for another GPU's ISA.
HIP_TARGET_SETTING = "KAMERTON_IREE_HIP_TARGET"
# runtime_query: the amdgpu kernel driver's KFD topology, one node per CPU or GPU agent; a GPU
# node's gfx_target_version encodes its ISA (major * 10000 + minor * 100 + stepping).
_KFD_TOPOLOGY_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
_GPU_ISA = re.compile(r"gfx[0-9a-f]{3,4}\Z")
# compile_target: the CPU route compiles at run time for the executing machine's own CPU
# (host) on IREE's local target device and its llvm-cpu backend with --iree-opt-data-tiling
# and IREE's CPU microkernels and floating-point contraction, so it measures IREE on that CPU;
# the observed target CPU and features are runtime_query evidence. Each executed route declares
# that contraction, and the CPU qualification judges the results.
_LLVM_CPU_COMPILER_ARGUMENTS = (
    "--iree-input-type=stablehlo",
    "--iree-hal-target-device=local",
    "--iree-hal-local-target-device-backends=llvm-cpu",
    "--iree-llvmcpu-target-cpu=host",
    "--iree-opt-data-tiling",
)


def _present_gpu_isas() -> set[str]:
    """The ISA of every GPU agent in the KFD topology; CPU agents report version zero."""
    isas: set[str] = set()
    try:
        nodes = sorted(_KFD_TOPOLOGY_NODES.iterdir())
    except OSError:
        return isas
    for node in nodes:
        try:
            lines = (node / "properties").read_text(encoding="ascii").splitlines()
        except OSError:
            continue
        for line in lines:
            name, _separator, value = line.partition(" ")
            if name == "gfx_target_version" and value.strip().isdigit() and int(value) > 0:
                isas.add(isa_from_target_version(int(value)))
    return isas


def isa_from_target_version(encoded: int) -> str:
    """Decode KFD's gfx_target_version: major*10000 + minor*100 + stepping, minor and stepping
    written as one hex digit each, so 110501 is gfx1151, 90010 gfx90a and 120001 gfx1201."""
    major, minor, stepping = encoded // 10000, encoded // 100 % 100, encoded % 100
    return f"gfx{major}{minor:x}{stepping:x}"


@cache
def hip_target_architecture() -> str:
    """The ISA the HIP route compiles for: the override, else the one GPU present.

    Read once per process, when the HIP route first needs it; the CPU route never reads it. A
    machine with no AMD GPU, or GPUs of more than one ISA and no override, has no HIP route: the
    refusal is the same typed condition as a missing HIP device record.
    """
    override = os.environ.get(HIP_TARGET_SETTING)
    if override is not None:
        if _GPU_ISA.fullmatch(override) is None:
            raise TargetIdentityNotObservedError(
                f"{HIP_TARGET_SETTING} must name one AMD GPU ISA such as gfx1100, not {override!r}"
            )
        return override
    present = sorted(_present_gpu_isas())
    if not present:
        raise TargetIdentityNotObservedError(
            "no AMD GPU in the KFD topology, so the IREE HIP route is unavailable on this machine;"
            f" set {HIP_TARGET_SETTING} to compile for another GPU"
        )
    if len(present) != 1:
        raise TargetIdentityNotObservedError(
            f"GPUs of several ISAs are present ({', '.join(present)});"
            f" set {HIP_TARGET_SETTING} to the one the HIP route compiles for"
        )
    return present[0]


def hip_compiler_arguments() -> tuple[str, ...]:
    """compile_target: the HIP route's compiler arguments for the detected or chosen ISA."""
    # Split-reduction prevents large 1D reductions (such as batch-16384 fused finiteness checks in
    # Network-2 loss/backward dispatches) from exceeding gfx1151's 64 KiB workgroup LDS limit.
    return (
        "--iree-input-type=stablehlo",
        "--iree-hal-target-device=hip",
        "--iree-dispatch-creation-enable-split-reduction",
        f"--iree-rocm-target={hip_target_architecture()}",
    )


def _selected_rocm_version() -> str:
    """Read selected deployment metadata, not proof of the runtime-loaded HIP library."""
    root = selected_rocm_root()
    try:
        path = selected_rocm_file(root, ".info/version")
        observed = path.read_text(encoding="utf-8").strip()
    except (OSError, RuntimeError) as error:
        raise RuntimeError("ROCm version identity is absent") from error
    if not observed:
        raise RuntimeError("ROCm version identity is empty")
    return observed


@dataclass(frozen=True, slots=True)
class _IreeRuntimeIdentity:
    """Immutable facts observed while opening the process-local IREE/HIP context."""

    compiler_version: str
    runtime_version: str
    rocm_version: str
    compiler_target_device: str
    target_architecture: str
    hal_driver: str
    hal_device_id: str
    hal_device_name: str
    hal_device_path: str
    hal_devices_enumerated: int


@dataclass(frozen=True, slots=True)
class _IreeRuntimeSelection:
    """Exact raw selected query record, bound to the same created HAL context."""

    identity: _IreeRuntimeIdentity
    selected_record_bytes: bytes


def _runtime_selection(
    identity: _IreeRuntimeIdentity, record: Mapping[str, object]
) -> _IreeRuntimeSelection:
    return _IreeRuntimeSelection(identity, rfc8785.dumps(cast(Any, dict(record))))
