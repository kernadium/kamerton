"""Real installed fixture hosts; discovery never widens a launched child's PATH."""

from __future__ import annotations

import subprocess
from pathlib import Path

from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    stage_test_git_executable,
)

from .fixture_host_paths import fixture_executable

__all__ = ["fixture_executable", "fixture_git", "stage_fixture_git"]


def stage_fixture_git(root: Path) -> None:
    """Stage the existing non-authoritative locator for this fixture's own Git root."""
    exclude = root / ".git/info/exclude"
    entry = "/build/coverage/tmp/test-tools.json"
    if entry not in exclude.read_text(encoding="utf-8").splitlines():
        with exclude.open("a", encoding="utf-8") as stream:
            stream.write("\n" + entry + "\n")
    stage_test_git_executable(root, {"PATH": str(fixture_executable().parent)})


def fixture_git(root: Path, *arguments: str) -> str:
    """Keep the shared tiny Git fixture's checked, captured ten-second command semantics."""
    return subprocess.run(
        (str(fixture_executable()), *arguments),
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
