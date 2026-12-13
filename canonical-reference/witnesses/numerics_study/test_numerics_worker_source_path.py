"""Actual pinned runtime preflight, without suite/scalar generation or runtime substitution."""

import json
import os
from pathlib import Path

import pytest

from kamerton_canonical.runner.suite.generation_source import (
    GenerationSourceError,
    generation_source_record,
)
from kamerton_canonical.runner.suite.suite_authority import _runtime_request
from tests.suite.test_generation_source import _git, _repository, git_executable
from witnesses.numerics_study import numerics_configuration_study as study
from witnesses.numerics_study import numerics_runtime_attestation as runtime

__all__ = ["git_executable"]


def test_should_load_declared_metadata_dependency_when_pinned_worker_is_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_executable: str,
) -> None:
    # Given: the actual generation profile and an ambient path that cannot provide its sources.
    request = _runtime_request()
    root = Path(__file__).resolve().parents[3]
    expected_source = {
        "source_commit": _git(git_executable, root, "rev-parse", "HEAD"),
        "source_dirty": bool(
            _git(git_executable, root, "status", "--porcelain", "--untracked-files=normal")
        ),
    }
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "not_a_source_root"))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not_a_repository"))
    # When: the real fresh-process preflight worker imports its source-owned metadata dependency.
    record = study.run_study(request)
    # Then: the original pinned profile is attested; no parent-path or runtime fallback is needed.
    assert record["requested_environment"] == runtime.requested_environment(request)
    assert record["requested_openblas"] == runtime.requested_openblas(request)
    assert record["source"] == expected_source
    assert runtime.validate_attestation(record["runtime_attestation"], request)


@pytest.mark.parametrize(
    "fault,reason",
    (
        pytest.param("duplicate", "duplicate", id="duplicate-key"),
        pytest.param("extra", "schema differs", id="unknown-field"),
        pytest.param("symlink", "not a regular file", id="symlink-locator"),
        pytest.param("relative", "not a resolved executable", id="relative-git"),
        pytest.param("julia", "not a resolved executable", id="invalid-optional-julia"),
    ),
)
def test_should_refuse_source_records_when_the_closed_host_locator_is_malformed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_executable: str,
    fault: str,
    reason: str,
) -> None:
    # Given: a real Git fixture and one malformed version of the existing local locator.
    root, _revision = _repository(tmp_path / "repository", git_executable)
    receipt = root / "build/coverage/tmp/test-tools.json"
    receipt.parent.mkdir(parents=True)
    tools = {"schema": "kamerton.coverage-test-tools/v1", "git_executable": git_executable}
    if fault == "extra":
        tools["unexpected_executable"] = git_executable
    elif fault == "relative":
        tools["git_executable"] = "git"
    elif fault == "julia":
        tools["julia_executable"] = str(tmp_path / "missing-julia")
    payload = json.dumps(tools).encode()
    if fault == "duplicate":
        payload = payload[:-1] + b',"schema":"duplicate"}'
    if fault == "symlink":
        other = tmp_path / "other-locator.json"
        other.write_bytes(payload)
        receipt.symlink_to(other)
    else:
        receipt.write_bytes(payload)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    # When: the actual source recorder resolves its required Git host before any source claim.
    with pytest.raises(GenerationSourceError, match=reason) as caught:
        generation_source_record(root)
    # Then: malformed custody cannot become a source record or open the closed PATH.
    assert "non-waivable" in str(caught.value)
    assert os.environ["PATH"] == str(empty)
