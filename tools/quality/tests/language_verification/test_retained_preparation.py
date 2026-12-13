"""Successful current .NET preparation is retained without a failed-round classification."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_artifacts, coverage_gate
from kamerton_quality.coverage_core.coverage_gate import write_canonical_json
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_raw_reuse
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_failure,
    coverage_round_state,
)
from kamerton_quality.language_verification import model, results, session, state, workflow

from tools.quality.tests.coverage_execution.test_coverage_failure import _dotnet_commands
from tools.quality.tests.language_verification.test_failure_isolation import _RUNTIME
from tools.quality.tests.language_verification.test_language_workflow import _component


def _preparation(root: Path) -> session.Session:
    coverage_failure.begin_round(root, "a" * 64, _dotnet_commands())
    coverage_failure.record_exit(root, "restore", 0)
    coverage_failure.record_exit(root, "build", 0)
    for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES:
        (root / coverage_dotnet_build.BUILD_ROOT / name).write_bytes(
            ("actual preparation " + name).encode()
        )
    native = coverage_execution._RunState(
        root, coverage_execution.default_coverage_paths(root), {}, True
    )
    native.prebuild_sha256 = "a" * 64
    native.journal_started = True
    integrity = coverage_raw_reuse.CoveragePart("integrity", {}, {}, (), {}, {}, "", (), {})
    return session.Session(native, _RUNTIME, {}, (), root / "build/current-attempt", (), integrity)


def test_should_retain_successful_forced_build_when_unchanged_dotnet_coverage_pass_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real successful build-only journal; the isolated selector keeps its original pass.
    current = _preparation(tmp_path)
    original = {
        path.name: path.read_bytes()
        for path in (tmp_path / coverage_dotnet_build.BUILD_ROOT).iterdir()
        if path.is_file()
    }
    binary = tmp_path / "kept.dll"
    binary.write_bytes(b"consumed binary remains live")
    kept = {"dotnet": {"status": "passed"}}
    monkeypatch.setattr(state, "select_passes", lambda *_args: (kept, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: {})
    monkeypatch.setattr(
        results, "finish", lambda *_args: (kept, {"dotnet": {"status": "retained_pass"}})
    )
    monkeypatch.setattr(workflow, "_collect", lambda *_args: pytest.fail("retained tests replayed"))
    document: dict[str, object] = {"quick_globals": ({"status": "passed"},)}
    language = model.Language("dotnet", (_component("dotnet_educational"),))
    # When: Real workflow cleanup selects successful preparation rather than failed quarantine.
    status = workflow._execute(current, (language,), "base", None, document)
    # Then: Exact preparation bytes survive, no failed bucket is created, and live binaries remain.
    assert status == 0 and document["status"] == "passed_with_retained_passes"
    cleanup = document["owned_round_cleanup"]
    assert isinstance(cleanup, dict) and cleanup["status"] == "retained_successful_preparation"
    archived = tuple((current.attempt / "build-records").rglob("*"))
    assert {path.name: path.read_bytes() for path in archived if path.is_file()} == original
    assert coverage_failure.round_residue(tmp_path) == ()
    assert not (tmp_path / coverage_dotnet_build.BUILD_ROOT / "failed").exists()
    assert binary.read_bytes() == b"consumed binary remains live"


@pytest.mark.parametrize(
    "failure",
    (
        pytest.param("failed-build", id="current-build-did-not-pass"),
        pytest.param("raw", id="unexpected-new-covered-output"),
    ),
)
def test_should_preserve_current_round_when_retained_preparation_is_not_successful(
    tmp_path: Path, failure: str
) -> None:
    # Given: A journal is inconsistent with successful build-only preparation, or raw output exists.
    current = _preparation(tmp_path)
    if failure == "failed-build":
        journal = dict(coverage_round_state.load(tmp_path))
        journal["observed_exits"] = {"restore": 0, "build": 1, "test": None}
        write_canonical_json(coverage_round_state.path(tmp_path), journal)
    else:
        raw = tmp_path / coverage_artifacts.DOTNET_RAW_PATH
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b"unowned fresh raw")
    before = coverage_round_state.path(tmp_path).read_bytes()
    # When: The success-only disposition validates the actual current journal and output ownership.
    with pytest.raises(
        ValueError, match=r"^retained \.NET preparation is incomplete or has unowned raw output$"
    ):
        session.finish_owned_round(current, dotnet_collected=False, dotnet_retained=True)
    # Then: No unproven preparation is cleared or relabeled as successful custody.
    assert coverage_round_state.path(tmp_path).read_bytes() == before
    assert not (current.attempt / "build-records").exists()
