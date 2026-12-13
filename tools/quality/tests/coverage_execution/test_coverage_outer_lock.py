"""Process-level controls for exclusive coverage execution ownership."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_quality.coverage_execution import coverage_outer

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

_QUALITY_SOURCE_ROOT = Path(__file__).parents[2] / "src"


def _quality_subprocess_environment() -> dict[str, str]:
    environment = os.environ.copy()
    prior_python_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(_QUALITY_SOURCE_ROOT.resolve()) + (
        os.pathsep + prior_python_path if prior_python_path else ""
    )
    return environment


def test_should_refuse_second_outer_run_when_first_run_holds_lock(tmp_path: Path) -> None:
    # Given: one process holding the lock and a second process with observable recovery
    install_decision(tmp_path)
    marker = tmp_path / "recovery-marker"
    marker.write_text("untouched", encoding="utf-8")
    child_source = """
import sys
from pathlib import Path
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.coverage_core.coverage_gate import CoverageError

root = Path(sys.argv[1])
marker = Path(sys.argv[2])
coverage_failure.recover_round = lambda _root: marker.write_text("recovered", encoding="utf-8")
try:
    coverage_execution.run_execute(root)
except CoverageError as error:
    print(error.rule_id)
    print(error)
    raise SystemExit(0)
raise SystemExit(7)
"""
    with coverage_outer.outer_run_lock(tmp_path):
        # When: the second process starts against the same repository
        completed = subprocess.run(
            (sys.executable, "-c", child_source, str(tmp_path), str(marker)),
            env=_quality_subprocess_environment(),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    # Then: it refuses immediately before treating the live run as crash debris
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        "COV001_COMMAND_FAILED",
        "COV001_COMMAND_FAILED: another coverage outer run is active",
    ]
    assert marker.read_text(encoding="utf-8") == "untouched"


def test_should_release_outer_run_lock_when_owner_is_hard_terminated(tmp_path: Path) -> None:
    # Given: a child process holding the outer-run lock until it is hard-killed
    child_source = """
import signal
import sys
from pathlib import Path
from kamerton_quality.coverage_execution.coverage_outer import outer_run_lock

with outer_run_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    signal.pause()
"""
    with subprocess.Popen(
        (sys.executable, "-c", child_source, str(tmp_path)),
        env=_quality_subprocess_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            readable, _writable, _exceptional = select.select((process.stdout,), (), (), 5.0)
            assert readable, "child did not acquire the outer-run lock"
            line = process.stdout.readline()
            if line != "locked\n":
                _stdout, stderr = process.communicate(timeout=5.0)
                pytest.fail(f"lock holder failed before acquisition: {stderr}")
            lock_path = tmp_path / "build/kamerton-coverage-execute.lock"
            lock_inode = lock_path.stat().st_ino
            # When: the operating system terminates the lock owner without cleanup code
            process.kill()
            process.wait(timeout=5.0)
            # Then: descriptor teardown releases the lock without stale-lock recovery
            assert process.returncode == -signal.SIGKILL
            with coverage_outer.outer_run_lock(tmp_path):
                pass
            assert lock_path.is_file()
            assert lock_path.stat().st_ino == lock_inode
        finally:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5.0)
