"""`kamerton bench reference-answer` runs in NUMERICS-001's pinned generation profile."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import NoReturn

import pytest
from kamerton_build import execution, pinned_cpu, process_environment
from kamerton_build.registry import BuildError, Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_UNSET = ("ATEN_CPU_CAPABILITY", "DNNL_MAX_CPU_ISA", "GLIBC_TUNABLES")
_SET = {
    "NPY_DISABLE_CPU_FEATURES": "X86_V4",
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_L2_SIZE": "2048",
    "OPENBLAS_NUM_THREADS": "1",
}
_PREREQUISITE = 3
_ATTEST = (
    "from kamerton_canonical.runner.suite import suite_authority\n"
    "suite_authority.capture_runtime_attestation()\n"
    "print('attested')\n"
)


class _DelegatedError(Exception):
    pass


def _capture_benchmark_environment(
    monkeypatch: pytest.MonkeyPatch, registry: Registry, arguments: list[str]
) -> dict[str, str]:
    observed: list[dict[str, str]] = []

    def replace(_host: str, _argv: list[str], environment: dict[str, str]) -> NoReturn:
        observed.append(environment)
        raise _DelegatedError

    monkeypatch.setattr(os, "execve", replace)
    monkeypatch.setattr(os, "chdir", lambda _path: None)
    with pytest.raises(_DelegatedError):
        execution.benchmark(registry, arguments, structured=True)
    return observed[0]


def _dispatched_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> dict[str, str]:
    """The environment the front door hands the benchmark process for these arguments."""
    registry = repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    decision = tmp_path / process_environment.NUMERICS_DECISION
    decision.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / process_environment.NUMERICS_DECISION, decision)
    return _capture_benchmark_environment(monkeypatch, registry, arguments)


def test_should_pin_the_generation_controls_when_reference_answer_is_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a CPU that runs the pinned OpenBLAS core, and a caller asking for other controls
    monkeypatch.setattr(pinned_cpu, "host_cpu", lambda: ("x86_64", frozenset({"avx2", "fma"})))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.cpu.hwcaps=-AVX2")
    # When: the front door dispatches reference-answer
    child = _dispatched_environment(
        tmp_path, monkeypatch, ["reference-answer", "--plan", "plan.json", "--state-root", "s"]
    )
    # Then: the child carries exactly NUMERICS-001's values, and the null controls are unset
    assert {name: child.get(name) for name in _SET} == _SET
    assert not any(name in child for name in _UNSET)


def test_should_leave_the_pinned_controls_out_when_another_bench_verb_is_dispatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: any benchmark verb other than reference-answer
    # When: the front door dispatches it
    child = _dispatched_environment(tmp_path, monkeypatch, ["report", "--state-root", "s"])
    # Then: no pinned control is added
    assert not any(name in child for name in _SET)


def test_should_refuse_before_launch_when_the_cpu_cannot_run_the_pinned_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a CPU without the pinned core's instructions
    monkeypatch.setattr(pinned_cpu, "host_cpu", lambda: ("aarch64", frozenset()))
    # When: the front door is asked to dispatch reference-answer
    with pytest.raises(BuildError) as refused:
        _dispatched_environment(tmp_path, monkeypatch, ["reference-answer", "--plan", "p.json"])
    # Then: it is refused before any process starts, with the reason and the prerequisite code
    assert "needs an x86-64 CPU" in str(refused.value)
    assert refused.value.code == _PREREQUISITE


def test_should_take_the_controls_from_numerics_001_when_they_are_read() -> None:
    # Given: the decision's own pinned generation profile
    decision = json.loads((ROOT / process_environment.NUMERICS_DECISION).read_bytes())
    stated = decision["normative_value"]["pinned_generation_profile"]["controls"]
    # When: the front door reads the controls, and applies them to a caller's values
    controls = process_environment.pinned_generation_controls(ROOT)
    applied = process_environment.with_pinned_generation_controls(
        {"GLIBC_TUNABLES": "x", "OPENBLAS_NUM_THREADS": "8", "PATH": "/bin"}, ROOT
    )
    # Then: they are the decision's, set or removed exactly as stated
    assert controls == stated == {**dict.fromkeys(_UNSET), **_SET}
    assert applied == {**_SET, "PATH": "/bin"}


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["reference-answer", "--plan", "plan.json"], id="reference-answer"),
        pytest.param(["report", "--state-root", "s"], id="other-verb"),
    ],
)
def test_should_pass_the_runtime_attestation_only_when_reference_answer_is_dispatched(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    # Given: the environment the front door of this checkout hands a benchmark child
    child = _capture_benchmark_environment(monkeypatch, Registry.load(ROOT), arguments)
    # When: the canonical reference captures its runtime attestation in a fresh process with it
    result = subprocess.run(
        (str(ROOT / ".venv/bin/python"), "-c", _ATTEST),
        cwd=ROOT,
        env=child,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    # Then: reference-answer's environment passes; without the controls the attestation refuses
    if arguments[0] == execution.REFERENCE_ANSWER:
        assert (result.returncode, result.stdout.strip()) == (0, "attested"), result.stderr
    else:
        assert result.returncode != 0
        assert "pinned runtime attestation capture failed" in result.stderr


def test_should_reach_the_benchmark_with_the_controls_when_kamerton_runs_reference_answer(
    tmp_path: Path,
) -> None:
    # Given: this checkout's own front door script, run by the system Python as a user runs it
    command = (
        str(ROOT / "kamerton"),
        "bench",
        "reference-answer",
        "--plan",
        str(tmp_path / "missing-plan.json"),
        "--state-root",
        str(tmp_path / "state"),
        "--json",
    )
    # When: it is asked for reference answers of a plan that does not exist
    shell_path = os.pathsep.join(
        dict.fromkeys(
            (str(fixture_executable("python3").parent), str(fixture_executable("dirname").parent))
        )
    )
    result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PATH": shell_path},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    # Then: the front door hands the command, with the pinned controls, to the benchmark, which
    # answers for itself; the front door itself does not fail
    printed = next(line for line in result.stderr.splitlines() if line.startswith("$ env -i "))
    assert all(f"{name}={value}" in printed.split() for name, value in _SET.items())
    assert not any(part.startswith(f"{name}=") for part in printed.split() for name in _UNSET)
    assert json.loads(result.stdout)["command"] == "reference-answer"
