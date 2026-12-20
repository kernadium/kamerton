"""Per-invocation command-log folders are announced, named on failure and listed when old."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_build import execution, native_rows
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_resources
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.coverage_rust import coverage_rust_environment

_DAY_SECONDS = 24 * 60 * 60
_FAILED = 1


def _folders(parent: Path, count: int, age_days: float) -> list[Path]:
    """Folders whose last change lies the given number of days back, oldest first."""
    folders: list[Path] = []
    for index in range(count):
        folder = parent / f"check-{index:02d}"
        folder.mkdir(parents=True)
        changed = time.time() - age_days * _DAY_SECONDS - (count - index)
        os.utime(folder, (changed, changed))
        folders.append(folder)
    return folders


_LISTING = "command-log folders for the run-folder cleanup: "


def test_should_list_only_the_oldest_folders_when_more_than_twenty_have_been_idle_a_week(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: twenty-two folders, all idle for eight days.
    parent = tmp_path / "build/quality/command-logs"
    folders = _folders(parent, 22, age_days=8)
    # When: a new invocation asks for its folder.
    fresh = execution_resources.fresh_log_directory(tmp_path, "check")
    # Then: one line names exactly the two oldest, oldest first, and every folder stays.
    assert capsys.readouterr().err == f"{_LISTING}{folders[0]} {folders[1]}\n"
    assert all(folder.is_dir() for folder in folders)
    assert fresh.is_dir() and fresh.parent == parent


def test_should_list_nothing_when_the_folders_past_twenty_changed_within_a_week(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: twenty-two folders, the oldest changed six days ago.
    folders = _folders(tmp_path / "build/quality/command-logs", 22, age_days=6)
    # When: a new invocation asks for its folder.
    execution_resources.fresh_log_directory(tmp_path, "check")
    # Then: nothing is listed, because a folder still in use may be that old.
    assert capsys.readouterr().err == ""
    assert all(folder.is_dir() for folder in folders)


def test_should_not_list_a_linked_folder_when_old_folders_are_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: twenty-one idle folders plus an old link to a folder outside the log folder.
    parent = tmp_path / "build/quality/command-logs"
    folders = _folders(parent, 21, age_days=8)
    outside = tmp_path / "outside"
    (outside / "kept").mkdir(parents=True)
    (parent / "linked").symlink_to(outside, target_is_directory=True)
    # When: a new invocation asks for its folder.
    execution_resources.fresh_log_directory(tmp_path, "check")
    # Then: only the oldest real folder is listed; the link and its folder are untouched.
    assert capsys.readouterr().err == f"{_LISTING}{folders[0]}\n"
    assert (parent / "linked").is_symlink() and (outside / "kept").is_dir()


def test_should_name_the_log_folder_when_a_native_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a native test whose only row fails.
    monkeypatch.setattr(execution, "_native_admission", lambda *_args: (None, {}))
    monkeypatch.setattr(execution, "_selected_components", lambda *_args: ([], {"rust_burn"}))
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(native_rows, "run_rows", lambda *_args: (False, []))
    registry = cast(Registry, SimpleNamespace(root=tmp_path))
    # When: the front door runs it.
    with pytest.raises(BuildError) as failure:
        execution.native(registry, (), "test", None)
    # Then: the failure and the start of the run both name the per-command log folder.
    (folder,) = (tmp_path / "build/quality/command-logs").iterdir()
    assert failure.value.code == _FAILED and str(folder) in str(failure.value)
    assert capsys.readouterr().err.endswith(f"per-command logs: {folder}\n")


def test_should_announce_the_log_folder_when_a_collection_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a coverage collection with nothing to run.
    state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False
    )
    callbacks = parallel.Callbacks(
        lambda *_: None, lambda *_: pytest.fail("launched"), lambda *_: None, lambda *_: None
    )
    # When: it starts without a named folder.
    errors = parallel.collect_independent_commands(state, (), callbacks=callbacks)
    # Then: its output names the fresh folder its commands log into.
    (folder,) = (tmp_path / "build/quality/command-logs").iterdir()
    assert not errors and folder.name.startswith("collection-")
    assert capsys.readouterr().err.endswith(f"per-command logs: {folder}\n")
