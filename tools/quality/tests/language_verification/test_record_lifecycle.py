"""Current-round retained build records have one owner and never erase historical attempts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.language_verification import capture, judgment, model, session

from tools.quality.tests.language_verification.test_failure_isolation import _RUNTIME
from tools.quality.tests.language_verification.test_language_workflow import _component


def test_should_share_one_artifact_copy_when_integrity_and_dotnet_retain_the_same_build(
    tmp_path: Path,
) -> None:
    # Given: One current build artifact and an owned current attempt directory.
    artifact = tmp_path / "bin/current.dll"
    artifact.parent.mkdir()
    artifact.write_bytes(b"actual captured test artifact")
    inputs = capture.PartRunInputs(
        cast(coverage_execution._RunState, SimpleNamespace(root=tmp_path)),
        _RUNTIME,
        {},
        (),
        tmp_path / "build/attempt",
    )
    # When: Both owning part records retain the same current bytes.
    first = capture._shared_build_record(inputs, artifact)
    inode = first.stat().st_ino
    second = capture._shared_build_record(inputs, artifact)
    # Then: Both records refer to one immutable copy, rather than two DLL/PDB archives.
    assert first == second and second.stat().st_ino == inode
    assert first.read_bytes() == artifact.read_bytes()


def test_should_refuse_reusing_artifact_copy_when_current_build_bytes_change(
    tmp_path: Path,
) -> None:
    # Given: A copy was retained from this attempt's original current build.
    artifact = tmp_path / "current.dll"
    artifact.write_bytes(b"before")
    inputs = capture.PartRunInputs(
        cast(coverage_execution._RunState, SimpleNamespace(root=tmp_path)),
        _RUNTIME,
        {},
        (),
        tmp_path / "build/attempt",
    )
    retained = capture._shared_build_record(inputs, artifact)
    artifact.write_bytes(b"after")
    # When: A second part tries to reference changed consumed build bytes.
    with pytest.raises(ValueError, match="current shared build evidence differs"):
        capture._shared_build_record(inputs, artifact)
    # Then: The original copy remains intact; overwrite is never used to manufacture equality.
    assert retained.read_bytes() == b"before"


def test_should_clear_only_owned_current_round_when_dotnet_records_are_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A current journal exists beside an unrelated historical retained attempt.
    historical = tmp_path / "build/old-attempt/raw"
    historical.parent.mkdir(parents=True)
    historical.write_bytes(b"historical evidence")
    state = SimpleNamespace(root=tmp_path, journal_started=True)
    current = session.Session(
        cast(coverage_execution._RunState, state),
        _RUNTIME,
        {},
        (),
        tmp_path / "build/current-attempt",
        (),
    )
    seen: list[Path] = []
    monkeypatch.setattr(coverage_failure, "clear_successful_round", seen.append)
    # When: The owner delegates cleanup to the existing successful-round lifecycle.
    result = session.finish_owned_round(current, dotnet_collected=True)
    # Then: No historical-bank traversal or deletion is introduced.
    assert seen == [tmp_path]
    assert result["status"] == "cleared_owned_current_dotnet_round"
    assert historical.read_bytes() == b"historical evidence"


def test_should_refuse_not_measured_claim_when_mojo_admission_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An ordinary Mojo component exists but its required current admission is absent.
    language = model.Language("mojo", (_component("mojo"),))
    monkeypatch.setattr(judgment, "load_engine_ids", lambda *_args: ("mojo",))
    monkeypatch.setattr(judgment, "read_mojo_admission", lambda *_args: (None, ()))
    # When: The unchanged language judge requests the genuine admission authority.
    with pytest.raises(ValueError, match="current Mojo coverage admission is absent"):
        judgment.judge_language(tmp_path, language, (), {})
    # Then: Not-measured status is not an unconditional substitute for a missing authority.
    assert language.part_id is None
