"""Parallel coverage shard combination, SysMonitor attestation, and stale-shard cleanup."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_execution_commands,
    coverage_execution_dependencies,
)
from kamerton_quality.language_verification import capture, session

_ROOT = Path(__file__).resolve().parents[4]
_MIN_PARALLEL_SHARDS = 2
_FULL_COVERAGE_PERCENT = 100.0


def _write_parallel_fixture(tmp_path: Path) -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "alpha.py").write_text(
        "def choose(flag: bool) -> int:\n    return 1 if flag else 2\n", encoding="utf-8"
    )
    (package / "beta.py").write_text(
        "def offset(flag: bool) -> int:\n    return 3 if flag else 4\n", encoding="utf-8"
    )
    (tmp_path / "test_alpha.py").write_text(
        "from pkg.alpha import choose\n"
        "def test_true(): assert choose(True) == 1\n"
        "def test_false(): assert choose(False) == 2\n",
        encoding="utf-8",
    )
    (tmp_path / "test_beta.py").write_text(
        "from pkg.beta import offset\n"
        "def test_true(): assert offset(True) == 3\n"
        "def test_false(): assert offset(False) == 4\n",
        encoding="utf-8",
    )
    rcfile = tmp_path / "parallel.coveragerc"
    rcfile.write_text(
        "[run]\nbranch = true\nrelative_files = true\nparallel = true\n"
        f"patch =\n    subprocess\nsource =\n    {package}\n",
        encoding="utf-8",
    )
    return rcfile


def test_should_combine_xdist_worker_shards_with_sysmonitor_when_parallel_coverage_runs(
    tmp_path: Path,
) -> None:
    # Given: a small package exercised by two xdist suites with parallel=true and patch=subprocess.
    rcfile = _write_parallel_fixture(tmp_path)
    data = tmp_path / ".coverage"
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(tmp_path),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "COVERAGE_FILE": str(data),
    }

    def run_cov(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            (sys.executable, "-m", "coverage", *args),
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    xdist = (
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-p",
        "xdist",
        "-n",
        "2",
        "--dist",
        "loadscope",
    )
    # When: suite A runs under xdist and combines, then suite B runs under xdist and appends.
    first = run_cov("run", f"--rcfile={rcfile}", *xdist, str(tmp_path / "test_alpha.py"))
    assert first.returncode == 0, first.stdout + first.stderr
    assert len(list(tmp_path.glob(".coverage.*"))) >= _MIN_PARALLEL_SHARDS
    assert run_cov("combine", f"--rcfile={rcfile}").returncode == 0
    assert not list(tmp_path.glob(".coverage.*")) and data.is_file()
    second = run_cov("run", f"--rcfile={rcfile}", *xdist, str(tmp_path / "test_beta.py"))
    assert second.returncode == 0, second.stdout + second.stderr
    assert run_cov("combine", "--append", f"--rcfile={rcfile}").returncode == 0
    assert run_cov("json", f"--rcfile={rcfile}", "-o", str(tmp_path / "cov.json")).returncode == 0
    report = json.loads((tmp_path / "cov.json").read_text(encoding="utf-8"))
    # Then: both modules reach 100% statement/branch coverage and erase leaves zero shards behind.
    assert report["files"]["pkg/alpha.py"]["summary"]["percent_covered"] == _FULL_COVERAGE_PERCENT
    assert report["files"]["pkg/beta.py"]["summary"]["percent_covered"] == _FULL_COVERAGE_PERCENT
    assert not list(tmp_path.glob(".coverage.*"))
    assert run_cov("erase", f"--rcfile={rcfile}").returncode == 0
    assert not list(tmp_path.glob(".coverage*"))


def test_should_refuse_and_quarantine_parallel_shards_when_collection_starts_or_fails(
    tmp_path: Path,
) -> None:
    # Given: a stale parallel coverage shard under build/coverage/python/.
    shard = tmp_path / "build/coverage/python/.coverage.host.1234.rand"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"stale shard")
    state = cast(
        coverage_execution._RunState,
        SimpleNamespace(
            root=tmp_path, environment={"COVERAGE_FILE": "build/coverage/python/.coverage"}
        ),
    )
    current = cast(session.Session, SimpleNamespace(state=state))
    # When: fresh-collection validation runs, and then partial failure retains collector artifacts.
    with pytest.raises(ValueError, match="prior Python database"):
        session._fresh_collection(current)
    destination = tmp_path / "build/attempt/python"
    destination.mkdir(parents=True)
    capture._retain_partial(state, "python", destination, ())
    # Then: stale shards are refused before collection and quarantined cleanly on failure.
    assert not coverage_execution_commands.python_coverage_data_paths(
        tmp_path, "build/coverage/python/.coverage"
    )
    assert (destination / "collector-data-shards" / shard.name).read_bytes() == b"stale shard"


def test_should_order_combine_dependencies_when_registered_parallel_commands_are_loaded() -> None:
    # Given: the live registered Python coverage commands from COV-001.json.
    commands = coverage_execution_dependencies.registered_commands(_ROOT)
    # When: dependency edges and per-part selections are derived.
    dependencies = coverage_execution_dependencies.command_dependencies(
        commands, dotnet_active=True
    )
    python_ids = {
        str(row["id"])
        for row in coverage_execution_dependencies.registered_part_commands(_ROOT, "python")
    }
    tooling_ids = {
        str(row["id"])
        for row in coverage_execution_dependencies.registered_part_commands(_ROOT, "tooling")
    }
    # Then: canonical combine precedes canonical JSON, merged combine follows all runs, and
    # both parts carry their exact combine steps.
    assert "python_coverage_run" in dependencies["python_canonical_suite_coverage_combine"]
    assert (
        "python_canonical_suite_coverage_combine"
        in dependencies["python_canonical_suite_coverage_json"]
    )
    assert {
        "python_coverage_run",
        "python_canonical_suite_coverage_json",
        "python_triton_coverage_run",
        "python_harness_coverage_run",
        "python_quality_coverage_run",
        "python_jax_coverage_run",
        "python_iree_coverage_run",
    } <= dependencies["python_coverage_combine"]
    assert "python_coverage_combine" in dependencies["python_coverage_json"]
    assert {"python_canonical_suite_coverage_combine", "python_coverage_combine"} <= python_ids
    assert "python_coverage_combine" in tooling_ids
    assert "python_canonical_suite_coverage_combine" not in tooling_ids
