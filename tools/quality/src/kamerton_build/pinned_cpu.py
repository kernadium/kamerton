"""Refuse, before launch, a pinned OpenBLAS kernel family that this CPU cannot run.

Reference numerics pin OpenBLAS's Haswell kernels (``OPENBLAS_CORETYPE=Haswell``) so runs
repeat bit for bit. Those kernels execute AVX2 and FMA instructions on x86-64; anywhere else,
forcing them stops the process with an illegal instruction. A command that pins them is
therefore refused before it starts, with the reason, when the CPU read at run time lacks
them. No other core type is substituted, because its kernels round differently.

The front door applies it before it starts a command that pins the core, and the quality
host's command line (``python -m kamerton_quality.host_checks``) applies it to the machine it
runs on. It uses only the standard library, so the front door can run it before any project
environment exists.
"""

from __future__ import annotations

import platform
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

PINNED_CORE = "Haswell"
# Contract: NUMERICS-001 fixes the L2 cache size, in KB, that the forced core's blocking assumes.
PINNED_L2_SIZE = "2048"
# compile_target: the instruction-set extensions each pinned OpenBLAS kernel family executes.
_REQUIRED_FEATURES = {PINNED_CORE: ("avx2", "fma")}
_X86_64 = frozenset({"x86_64", "amd64"})
_CPUINFO = Path("/proc/cpuinfo")
_ASSIGNMENT = re.compile(r"OPENBLAS_CORETYPE=(.*)", re.DOTALL)

Cpu = tuple[str, frozenset[str]]


def cpu_flags(cpuinfo: str) -> frozenset[str]:
    """The feature flags of the first processor that a /proc/cpuinfo text lists."""
    for line in cpuinfo.splitlines():
        name, separator, value = line.partition(":")
        if separator and name.strip() in {"flags", "Features"}:
            return frozenset(value.split())
    return frozenset()


def host_cpu() -> Cpu:
    """This machine's architecture and CPU flags, read at run time; unreadable flags are none."""
    try:
        flags = cpu_flags(_CPUINFO.read_text(encoding="utf-8"))
    except OSError:
        flags = frozenset()
    return platform.machine(), flags


def core_refusal(core: str, machine: str, flags: Collection[str]) -> str | None:
    """Why a pinned core cannot run on this CPU; None when it can or has no known needs."""
    required = _REQUIRED_FEATURES.get(core)
    if required is None:
        return None
    if machine.lower() not in _X86_64:
        return (
            f"OPENBLAS_CORETYPE={core} needs an x86-64 CPU with "
            f"{' and '.join(required)}; this CPU is {machine or 'of unknown architecture'}"
        )
    missing = [feature for feature in required if feature not in flags]
    if missing:
        return (
            f"OPENBLAS_CORETYPE={core} needs {' and '.join(required)}; "
            f"this x86-64 CPU lacks {' and '.join(missing)}"
        )
    return None


def command_refusal(
    argv: Sequence[str], environment: Mapping[str, str], cpu: Cpu | None = None
) -> str | None:
    """The refusal for a command that pins an OpenBLAS core this CPU cannot run, if any."""
    assigned = [match.group(1) for match in map(_ASSIGNMENT.fullmatch, argv) if match]
    core = assigned[-1] if assigned else environment.get("OPENBLAS_CORETYPE")
    if not core:
        return None
    machine, flags = host_cpu() if cpu is None else cpu
    return core_refusal(core, machine, flags)
