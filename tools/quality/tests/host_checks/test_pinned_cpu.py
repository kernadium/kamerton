"""Pinned Haswell OpenBLAS kernels are refused before launch on a CPU that cannot run them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from kamerton_build import pinned_cpu
from kamerton_quality import execution_resources

_X86_CPUINFO = "processor\t: 0\nvendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx avx2 fma\n"
_ARM_CPUINFO = "processor\t: 0\nFeatures\t: fp asimd evtstrm crc32\nCPU implementer\t: 0x41\n"
_SIMULATED_ARM = ("aarch64", frozenset({"fp", "asimd"}))
_REFUSED = 2  # contract: the configuration status for a command that cannot run here


@pytest.mark.parametrize(
    ("cpuinfo", "flags"),
    (
        pytest.param(_X86_CPUINFO, {"fpu", "sse2", "avx", "avx2", "fma"}, id="x86-flags"),
        pytest.param(_ARM_CPUINFO, {"fp", "asimd", "evtstrm", "crc32"}, id="arm-features"),
        pytest.param("processor\t: 0\n", set(), id="no-flag-line"),
    ),
)
def test_should_read_cpu_flags_when_cpuinfo_lists_them(cpuinfo: str, flags: set[str]) -> None:
    # Given: The processor description a Linux CPU publishes.
    # When: Its feature flags are read.
    found = pinned_cpu.cpu_flags(cpuinfo)
    # Then: The x86 "flags" and ARM "Features" lines both give the flag set.
    assert found == flags


@pytest.mark.parametrize(
    ("machine", "flags", "reason"),
    (
        pytest.param("x86_64", {"avx", "fma"}, "lacks avx2", id="x86-without-avx2"),
        pytest.param("x86_64", {"avx", "avx2"}, "lacks fma", id="x86-without-fma"),
        pytest.param("x86_64", {"sse2"}, "lacks avx2 and fma", id="x86-without-both"),
        pytest.param("aarch64", {"asimd"}, "this CPU is aarch64", id="arm-linux"),
        pytest.param("arm64", set(), "this CPU is arm64", id="arm-mac"),
    ),
)
def test_should_refuse_haswell_kernels_when_the_cpu_cannot_run_them(
    machine: str, flags: set[str], reason: str
) -> None:
    # Given: A simulated CPU without the instructions the Haswell kernels execute.
    # When: The pinned core is checked against it.
    refusal = pinned_cpu.core_refusal(pinned_cpu.PINNED_CORE, machine, flags)
    # Then: It is refused with the reason, never left to an illegal instruction.
    assert refusal is not None and reason in refusal


def test_should_allow_haswell_kernels_when_the_cpu_has_avx2_and_fma() -> None:
    # Given: A simulated x86-64 CPU with AVX2 and FMA.
    # When: The pinned core is checked against it.
    refusal = pinned_cpu.core_refusal(pinned_cpu.PINNED_CORE, "x86_64", {"avx2", "fma"})
    # Then: Nothing is refused.
    assert refusal is None


@pytest.mark.parametrize(
    ("assignment", "environment"),
    (
        pytest.param(("OPENBLAS_CORETYPE=Haswell",), {}, id="pinned-in-argv"),
        pytest.param((), {"OPENBLAS_CORETYPE": "Haswell"}, id="pinned-in-environment"),
    ),
)
def test_should_refuse_before_launch_when_a_command_pins_haswell_on_such_a_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assignment: tuple[str, ...],
    environment: dict[str, str],
) -> None:
    # Given: A simulated ARM CPU and a pinned command that would leave a marker if it ran.
    monkeypatch.setattr(pinned_cpu, "host_cpu", lambda: _SIMULATED_ARM)
    marker = tmp_path / "started"
    argv = ("env", *assignment, sys.executable, "-c", f"open({str(marker)!r}, 'w').close()")
    # When: The shared command executor is asked to run it with a per-command log.
    status = execution_resources.run_forwarded(
        argv, cwd=tmp_path, env=environment, log_stem=tmp_path / "row"
    )
    # Then: It is refused with the configuration status, never started, and the log says why.
    assert status == _REFUSED and not marker.exists()
    assert "needs an x86-64 CPU" in (tmp_path / "row.stderr.log").read_text(encoding="utf-8")


def test_should_launch_command_when_it_pins_no_openblas_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The same simulated CPU and a command that pins no OpenBLAS core.
    monkeypatch.setattr(pinned_cpu, "host_cpu", lambda: _SIMULATED_ARM)
    marker = tmp_path / "started"
    argv = (sys.executable, "-c", f"open({str(marker)!r}, 'w').close()")
    # When: The shared command executor runs it.
    status = execution_resources.run_forwarded(argv, cwd=tmp_path, env={})
    # Then: It runs as before.
    assert status == 0 and marker.exists()
