"""Shared real-process fixtures and helpers for --fail-fast tests."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import pytest
from kamerton_build import execution, native_rows
from kamerton_build.registry import Registry
from kamerton_quality import execution_resources, unrun_tests
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_evidence import coverage_parts_annex
from kamerton_quality.coverage_execution import coverage_execution_dependencies
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.language_verification import (
    model,
    release,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.checker_controls.numerics_profile_test_support import (
    stub_passing_numerics_profile,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

BUDGETS = SourceBudgets(450, 80, 300, 10)
EXPECTED_TREE_PIDS = 3
EXPECTED_CLI_PIDS = 2
CHILD_WAIT_SECONDS = 15.0
CHILD_POLL_SECONDS = 0.02
CHILD_HOLD_SECONDS = 60
DEFAULT_BOUND_SECONDS = 30.0
WAIT_TIMEOUT_EXIT = 124
_BOUNDED_REAP_SECONDS = 5.0
INTEGRATED_VERIFIER_SCRIPT = "\n".join(
    (
        "import os, pathlib, sys",
        "sys.path[:0] = sys.argv[1].split(os.pathsep)",
        "from kamerton_quality import gate_registry",
        "pathlib.Path(sys.argv[2]).write_text(str(os.getpid()), encoding='ascii')",
        "comp = gate_registry.QualityComponent(",
        "    'cpp_hip', 'compiled', pathlib.Path('src/cpp/hip'),",
        "    {'test': (tuple(sys.argv[4:]),)}, gate_registry.APPROVED_BUDGETS,",
        ")",
        "logs = pathlib.Path(sys.argv[3])",
        "logs.mkdir(parents=True, exist_ok=True)",
        "rec = gate_registry.GateRecording(logs, fail_fast=True)",
        "gate_registry.run_registered_gates(",
        "    logs.parent, (comp,), comparison_ref='main', recording=rec",
        ")",
    )
)
INTEGRATED_FRONTDOOR_SCRIPT = "\n".join(
    (
        "import fcntl, os, pathlib, sys",
        "sys.path[:0] = sys.argv[1].split(os.pathsep)",
        "from kamerton_build import execution, native_rows",
        "fd = os.open(sys.argv[2], os.O_RDWR)",
        "fcntl.flock(fd, fcntl.LOCK_EX)",
        "cmd = [",
        "    sys.executable, '-c', sys.argv[3], sys.argv[1],",
        "    sys.argv[4], sys.argv[5], *sys.argv[6:], '--fail-fast',",
        "]",
        "with native_rows.ending_commands_on_interrupt(True):",
        "    execution.run_verification(pathlib.Path(sys.argv[5]).parent, cmd)",
    )
)
REAL_CLI_FAIL_FAST_SCRIPT = "\n".join(
    (
        "import os, pathlib, signal, sys",
        "sys.path[:0] = sys.argv[1].split(os.pathsep)",
        "from kamerton_build import cli, execution, shared_tools",
        "root = pathlib.Path(sys.argv[2]).resolve()",
        "sys.prefix = str(root / '.venv')",
        "shared_tools.CHECKOUT_ROOT = root",
        "execution._quality_ready = lambda *_args: None",
        "execution.require_tools = lambda *_args: {}",
        "real_run = execution.run_verification",
        "child_cmd = [",
        "    sys.executable, '-c',",
        "    'import os, pathlib, signal, subprocess, sys, time; '",
        "    'signal.signal(signal.SIGTERM, signal.SIG_IGN); '",
        '    \'gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); \'',
        "    'p = pathlib.Path(sys.argv[1]); '",
        '    \'p.write_text(f"{os.getpid()} {gc.pid}", encoding="ascii"); \'',
        "    'time.sleep(60)',",
        "    sys.argv[3], '--fail-fast',",
        "]",
        "execution.run_verification = lambda r, argv, *, supervised=False: real_run(",
        "    r, child_cmd if '--fail-fast' in argv else child_cmd[:-1], supervised=supervised",
        ")",
        "raise SystemExit(cli.main([",
        "    'check', '--changed', '--development-output', str(root / 'build/dev'),",
        "    '--comparison-ref', 'main', '--fail-fast', '--repository-root', str(root), '--json',",
        "]))",
    )
)


def start_real_cli_fail_fast(root: Path, pid_file: Path) -> subprocess.Popen[bytes]:
    """Launch a real cli.main --changed --fail-fast process without KAMERTON_GPU_AUTHORITY."""
    (root / ".venv/bin").mkdir(parents=True, exist_ok=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("KAMERTON_GPU_")}
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            REAL_CLI_FAIL_FAST_SCRIPT,
            os.pathsep.join(sys.path),
            str(root),
            str(pid_file),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def component(identifier: str, path: str, **gates: tuple[tuple[str, ...], ...]) -> QualityComponent:
    return QualityComponent(identifier, "compiled", Path(path), gates, BUDGETS)


def running(pid: int) -> bool:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    except OSError:
        return False
    return text[text.rfind(")") + 2 :].split()[0] not in {"Z", "X"}


def cleanup_pids(*pid_files: Path) -> None:
    for pid_file in pid_files:
        for candidate in (pid_file, pid_file.with_name(f"{pid_file.name}.tmp")):
            if not candidate.exists():
                continue
            for word in candidate.read_text(encoding="ascii").split():
                with suppress(ValueError, ProcessLookupError, PermissionError):
                    os.kill(int(word), signal.SIGKILL)


def _bounded_wait_shell(path: Path, sleep: str, max_wait_seconds: float) -> str:
    ticks = max(1, int(max_wait_seconds / CHILD_POLL_SECONDS))
    return (
        f"n=0; while [ ! -s '{path}' ]; do "
        f'n=$((n + 1)); [ "$n" -le {ticks} ] || exit {WAIT_TIMEOUT_EXIT}; '
        f"{sleep} {CHILD_POLL_SECONDS}; done"
    )


def run_bounded[ResultT](
    action: Callable[[], ResultT],
    *,
    timeout_seconds: float = DEFAULT_BOUND_SECONDS,
    on_timeout: Callable[[], None] = execution_resources.end_supervised_commands,
) -> ResultT:
    """Run a synchronous supervised test call with a hard bound so stalled children cannot hang."""
    outcome: list[ResultT] = []
    errors: list[BaseException] = []

    def target() -> None:
        try:
            outcome.append(action())
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout=timeout_seconds)
    if worker.is_alive():
        on_timeout()
        worker.join(timeout=_BOUNDED_REAP_SECONDS)
        raise TimeoutError(f"supervised test call exceeded {timeout_seconds:g}s bound")
    if errors:
        raise errors[0]
    return outcome[0]


def run_native_rows_bounded(
    registry: Registry,
    selected: list[QualityComponent],
    options: execution.NativeOptions,
    logs: Path,
    *,
    timeout_seconds: float = DEFAULT_BOUND_SECONDS,
) -> tuple[bool, list[dict[str, object]]]:
    """Run native_rows.run_rows under a hard wall-clock bound with supervised teardown."""
    return run_bounded(
        lambda: native_rows.run_rows(registry, selected, options, {}, logs),
        timeout_seconds=timeout_seconds,
    )


def slow_tree_command(
    pid_file: Path,
    escaped_file: Path,
    *,
    ignore_term_escaped: bool = False,
    max_wait_seconds: float = CHILD_WAIT_SECONDS,
    hold_seconds: int = CHILD_HOLD_SECONDS,
) -> tuple[str, ...]:
    """A real shell that starts a same-group child and an escaped-session helper, then waits."""
    shell = str(fixture_executable("sh"))
    sleep = str(fixture_executable("sleep"))
    setsid = str(fixture_executable("setsid"))
    mv = str(fixture_executable("mv"))
    trap_prefix = "trap '' TERM INT; " if ignore_term_escaped else ""
    escaped_body = (
        f'{trap_prefix}echo $$ > "$1.tmp" && {mv} "$1.tmp" "$1" || exit {WAIT_TIMEOUT_EXIT}; '
        f"exec {sleep} {hold_seconds}"
    )
    wait_escaped = _bounded_wait_shell(escaped_file, sleep, max_wait_seconds)
    script = (
        f"{sleep} {hold_seconds} >/dev/null 2>&1 & child=$!; "
        f"{setsid} {shell} -c '{escaped_body}' _ '{escaped_file}' "
        ">/dev/null 2>&1 & "
        f"{wait_escaped}; "
        f"IFS= read -r escaped < '{escaped_file}' || exit {WAIT_TIMEOUT_EXIT}; "
        f'[ -n "$escaped" ] || exit {WAIT_TIMEOUT_EXIT}; '
        f'printf \'%s %s %s\\n\' "$$" "$child" "$escaped" > \'{pid_file}.tmp\' && '
        f"{mv} '{pid_file}.tmp' '{pid_file}' || exit {WAIT_TIMEOUT_EXIT}; "
        f"{sleep} {hold_seconds}; exit {WAIT_TIMEOUT_EXIT}"
    )
    return (shell, "-c", script)


def wait_then_fail_command(
    pid_file: Path, *, exit_code: int = 1, max_wait_seconds: float = CHILD_WAIT_SECONDS
) -> tuple[str, ...]:
    """Wait up to max_wait_seconds for the sibling's process tree, then exit non-zero."""
    shell = str(fixture_executable("sh"))
    sleep = str(fixture_executable("sleep"))
    wait_pids = _bounded_wait_shell(pid_file, sleep, max_wait_seconds)
    return (shell, "-c", f"{wait_pids}; exit {exit_code}")


def marker_command(marker: Path) -> tuple[str, ...]:
    shell = str(fixture_executable("sh"))
    return (shell, "-c", f"echo ran > '{marker}'")


def setup_release_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        release, "_context", lambda _root: {"source": "current", "runtime": "observed"}
    )
    monkeypatch.setattr(coverage_parts_annex, "refuse_full_run_annex", lambda _root: None)
    monkeypatch.setattr(unrun_tests, "find_findings", lambda _root: [])
    stub_passing_numerics_profile(monkeypatch)
    monkeypatch.setattr(
        coverage_execution_dependencies,
        "registered_commands",
        lambda _root: ({"id": "coverage_census"},),
    )


def stub_workflow_execute(
    monkeypatch: pytest.MonkeyPatch,
    runtime: object,
    collect: Callable[[model.Language, session.Session, str], results.Collected],
) -> None:
    monkeypatch.setattr(state, "select_passes", lambda *_args: ({}, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: runtime)
    monkeypatch.setattr(
        session, "finish_owned_round", lambda *_args, **_kwargs: {"status": "not_started"}
    )
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: {})
    monkeypatch.setattr(workflow, "_collect", collect)
    monkeypatch.setattr(
        results,
        "finish",
        lambda collected, *_args: (
            {},
            {
                row.language.language_id: {"status": "passed" if row.ordinary_passed else "failed"}
                for row in collected
            },
        ),
    )
