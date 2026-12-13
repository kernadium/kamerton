"""Actual closed-PATH fixture locators and the production development Git consumer."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_raw_reuse
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from kamerton_quality.coverage_execution.coverage_environment_hosts import stage_test_git_executable
from kamerton_quality.development import development_selection
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    fixture_git,
    stage_fixture_git,
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("git", id="git"),
        pytest.param("cmake", id="cmake"),
        pytest.param("clang-format", id="clang-format"),
        pytest.param("rm", id="rm"),
    ],
)
def test_should_find_real_fixture_hosts_when_only_a_git_locator_is_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Given: the existing locator stages a real host before the fixture's PATH closes.
    host = fixture_executable()
    stage_test_git_executable(tmp_path, {"PATH": str(host.parent)})
    monkeypatch.setenv("PATH", "")
    # When: test setup discovers an installed host without exporting a wider child PATH.
    selected = fixture_executable(name, repository_root=tmp_path)
    # Then: the canonical regular executable is real; the child environment remains closed.
    assert selected == selected.resolve(strict=True)
    assert selected.is_file() and os.access(selected, os.X_OK)
    assert os.environ["PATH"] == ""


@pytest.mark.parametrize(
    "staged",
    [pytest.param(True, id="real-staged-git"), pytest.param(False, id="missing-locator")],
)
def test_should_preserve_git_selection_when_the_development_child_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staged: bool
) -> None:
    # Given: an actual source repository, with or without its own explicit tool locator.
    host = fixture_executable()
    subprocess.run(
        (str(host), "init", "-q", "--object-format=sha1", str(tmp_path)),
        check=True,
        capture_output=True,
        timeout=30,
    )
    if staged:
        stage_fixture_git(tmp_path)
    monkeypatch.setenv("PATH", "")
    # When: the production consumer resolves Git instead of relying on a bare command token.
    if not staged:
        with pytest.raises(RegistryError, match="locator"):
            development_selection._git(tmp_path, "rev-parse", "--show-object-format")
        return
    observed = development_selection._git(tmp_path, "rev-parse", "--show-object-format")
    # Then: real Git returns its status/output and the ignored locator is not a source input.
    assert observed == ("sha1\n",)
    assert development_selection._untracked(tmp_path) == ()
    assert os.environ["PATH"] == ""
    with pytest.raises(RegistryError, match="Git input is unavailable"):
        development_selection._git(tmp_path, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    "defect", [pytest.param("missing", id="missing"), pytest.param("malformed", id="malformed")]
)
def test_should_preserve_public_refusal_when_a_part_source_locator_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: actual clean source and a real captured Git command, but an unavailable locator.
    root = tmp_path / "source"
    root.mkdir()
    host = fixture_executable()
    fixture_git(root, "init", "-q")
    stage_fixture_git(root)
    (root / "control.txt").write_text("real source control\n")
    fixture_git(root, "add", ".")
    fixture_git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "source",
    )
    command = (str(host), "--version")
    result = subprocess.run(command, capture_output=True, check=True, timeout=30)
    artifact = tmp_path / "captured.txt"
    artifact.write_bytes(result.stdout)
    capture = coverage_raw_reuse.PartCapture(
        {"control.txt": hashlib.sha256((root / "control.txt").read_bytes()).hexdigest()},
        ({"id": "test-only-git-control", "argv": command, "observed_exit": result.returncode},),
        (artifact,),
        {"status": "passed"},
    )
    locator = root / "build/coverage/tmp/test-tools.json"
    if defect == "missing":
        locator.unlink()
    else:
        document = json.loads(locator.read_bytes())
        document["git_executable"] = "relative/git"
        locator.write_text(json.dumps(document))
    monkeypatch.setenv("PATH", "")
    # When: the real recorder resolves its host before granting any part/source authentication.
    with pytest.raises(CoverageArtifactError, match="source Git host is unavailable"):
        coverage_raw_reuse.record_part(root, "integrity", "test-only-attempt", capture)
    # Then: missing/malformed locators remain public refusals and pytest PATH stays closed.
    assert os.environ["PATH"] == ""
