"""Real-interpreter startup checks for the docs-site PYTHONPATH in workflows and quality gates."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[5]
_REQUIRED_CANONICAL_PATHS = ("canonical-reference/src", "canonical-reference")
_RUNTIME_ENTRYPOINT_PROBE = """
from pathlib import Path
import kamerton_quality.docs_site.__main__ as cli
from kamerton_benchmark.publication.public_rows.work import registered_point_work
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.facts.measurement_facts import machine_limits_facts
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.results.reader import read_preview_results

root = Path.cwd()
facts = machine_limits_facts(root, load_engine_catalog(root, current_engines(root)))
work = registered_point_work(
    root, "diagnostic_network_2_batch1_existing_2a_streams", "forward", "bf16"
)
results = read_preview_results(root, None)
assert callable(cli.main)
assert facts["compute_point_intensity_floor"] == 64
assert work.operations > 0
assert results.revision is None
"""


def _workflow_pythonpath(relative_path: str) -> str:
    source = (_REPO_ROOT / relative_path).read_text(encoding="utf-8")
    matches = re.findall(r"^\s*PYTHONPATH:\s*(\S+)\s*$", source, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one PYTHONPATH in {relative_path}, got {matches!r}"
    return str(matches[0])


def _quality_gate_pythonpath(gate: str, subcommand: str) -> str:
    registry = json.loads((_REPO_ROOT / "spec/quality-gates.json").read_text(encoding="utf-8"))
    docs_component = next(
        row for row in registry["components"] if row["component_id"] == "docs_site"
    )
    matching = [
        command
        for command in docs_component["gates"][gate]
        if "kamerton_quality.docs_site" in command and command[-1] == subcommand
    ]
    assert len(matching) == 1, f"expected one docs_site {gate}/{subcommand} command"
    env_entries = [token for token in matching[0] if token.startswith("PYTHONPATH=")]
    assert len(env_entries) == 1, f"expected one PYTHONPATH entry in {matching[0]!r}"
    return str(env_entries[0].removeprefix("PYTHONPATH="))


def _strip_canonical_paths(pythonpath: str) -> str:
    kept = [
        entry for entry in pythonpath.split(os.pathsep) if entry not in _REQUIRED_CANONICAL_PATHS
    ]
    return os.pathsep.join(kept)


def _run_python(args: tuple[str, ...], pythonpath: str) -> subprocess.CompletedProcess[str]:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": pythonpath,
    }
    return subprocess.run(
        (sys.executable, *args),
        cwd=_REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("source_label", "pythonpath_loader"),
    [
        pytest.param("pages-workflow", lambda: _workflow_pythonpath(".github/workflows/pages.yml")),
        pytest.param(
            "quality-workflow", lambda: _workflow_pythonpath(".github/workflows/quality.yml")
        ),
        pytest.param(
            "quality-gate-lint-scripts", lambda: _quality_gate_pythonpath("lint", "lint-scripts")
        ),
        pytest.param("quality-gate-build", lambda: _quality_gate_pythonpath("test", "build")),
        pytest.param("quality-gate-check", lambda: _quality_gate_pythonpath("test", "check")),
    ],
    ids=[
        "pages-workflow",
        "quality-workflow",
        "quality-gate-lint-scripts",
        "quality-gate-build",
        "quality-gate-check",
    ],
)
def test_should_start_docs_site_with_real_python_when_using_declared_pythonpath(
    source_label: str,
    pythonpath_loader: Callable[[], str],
) -> None:
    # Given: the exact PYTHONPATH declared by the workflow or docs quality gate, with no stub
    # and no ambient PYTHONPATH inherited from the test runner.
    declared_pythonpath = pythonpath_loader()
    parts = declared_pythonpath.split(os.pathsep)
    stripped_pythonpath = _strip_canonical_paths(declared_pythonpath)

    # When: running the real interpreter for CLI startup and runtime entrypoints with the declared
    # PYTHONPATH versus a negative control omitting canonical-reference paths.
    help_run = _run_python(("-m", "kamerton_quality.docs_site", "--help"), declared_pythonpath)
    runtime_run = _run_python(("-c", _RUNTIME_ENTRYPOINT_PROBE), declared_pythonpath)
    help_missing = _run_python(("-m", "kamerton_quality.docs_site", "--help"), stripped_pythonpath)
    missing_canonical_run = _run_python(("-c", _RUNTIME_ENTRYPOINT_PROBE), stripped_pythonpath)

    # Then: every declared PYTHONPATH includes canonical-reference paths and runs cleanly, while
    # removing canonical-reference/src reproduces ModuleNotFoundError for kamerton_canonical.
    for required in _REQUIRED_CANONICAL_PATHS:
        assert required in parts, f"{source_label} missing {required}"
    assert help_run.returncode == 0, help_run.stderr
    assert "lint-scripts" in help_run.stdout and "build" in help_run.stdout
    assert runtime_run.returncode == 0, runtime_run.stderr
    for failure in (help_missing, missing_canonical_run):
        assert failure.returncode != 0
        assert "ModuleNotFoundError" in failure.stderr
        assert "kamerton_canonical" in failure.stderr
