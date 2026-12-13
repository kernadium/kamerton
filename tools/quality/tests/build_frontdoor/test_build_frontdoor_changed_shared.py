"""A scoped check also runs the shared components that its change touches."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from kamerton_build import changed_components, execution
from kamerton_build.registry import BuildError
from kamerton_quality import bootstrap

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_COMPONENTS = (
    {"component_id": "smoke_harness", "path": "tools/test-harness"},
    {"component_id": "benchmark_tui", "path": "tools/benchmark-tui"},
    {"component_id": "rust_educational", "path": "src/rust/educational"},
)
_SHARED = ("smoke_harness", "benchmark_tui")


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(
        [
            str(fixture_executable("git")),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-C",
            str(root),
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def base(tmp_path: Path) -> Path:
    for name in (
        "tools/test-harness/a.py",
        "tools/benchmark-tui/b.py",
        "src/rust/other.rs",
        "notes.txt",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1\n")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def test_should_name_the_harness_when_a_file_under_its_path_is_committed_after_the_reference(
    base: Path,
) -> None:
    # Given: a commit after the reference that edits a harness file.
    (base / "tools/test-harness/a.py").write_text("x = 2\n")
    _git(base, "commit", "-q", "-am", "change")
    # When: the changed shared components are read against the first commit.
    changed = changed_components.changed_shared(base, _COMPONENTS, _SHARED, "HEAD~1")
    # Then: only the harness is named.
    assert changed == {"smoke_harness"}


def test_should_name_nothing_when_no_shared_file_changed(base: Path) -> None:
    # Given: a change outside every shared path and outside engine source roots.
    (base / "notes.txt").write_text("x = 2\n")
    # When: the changed shared components are read.
    # Then: none is named, so no row is added.
    assert changed_components.changed_shared(base, _COMPONENTS, _SHARED, "HEAD") == set()


def test_should_name_a_component_when_a_new_untracked_file_is_under_its_path(base: Path) -> None:
    # Given: a new file under the TUI, and an edit in the working tree of the harness.
    (base / "tools/benchmark-tui/new.py").write_text("y = 1\n")
    (base / "tools/test-harness/a.py").write_text("x = 3\n")
    # When: the changed shared components are read.
    changed = changed_components.changed_shared(base, _COMPONENTS, _SHARED, "HEAD")
    # Then: both are named.
    assert changed == {"smoke_harness", "benchmark_tui"}


def test_should_match_whole_path_segments_when_a_sibling_folder_shares_the_prefix(
    base: Path,
) -> None:
    # Given: a quality component and a sibling folder whose name starts with the same text.
    components = ({"component_id": "quality_tools", "path": "tools/quality"},)
    (base / "tools/quality-extra").mkdir()
    (base / "tools/quality-extra/c.py").write_text("z = 1\n")
    # When: only the sibling has a change.
    changed = changed_components.changed_shared(base, components, ("quality_tools",), "HEAD")
    # Then: the component is not named.
    assert changed == set()


def test_should_name_the_component_when_a_file_under_its_path_is_deleted_or_renamed_away(
    base: Path,
) -> None:
    # Given: the harness file is renamed out of its folder and the TUI file is deleted.
    _git(base, "mv", "tools/test-harness/a.py", "src/rust/moved.py")
    _git(base, "rm", "-q", "tools/benchmark-tui/b.py")
    # When: the changed shared components are read.
    changed = changed_components.changed_shared(base, _COMPONENTS, _SHARED, "HEAD")
    # Then: both are named, because the old path of a rename counts as a change.
    assert changed == {"smoke_harness", "benchmark_tui"}


def test_should_fail_closed_when_a_changed_file_name_is_not_valid_utf8(base: Path) -> None:
    # Given: a new file whose name is not UTF-8.
    (base / os.fsdecode(b"tools/test-harness/bad\xff.py")).write_text("x = 1\n")
    # When: the changed shared components are read.
    # Then: the selection refuses it as a build error.
    with pytest.raises(BuildError, match="not valid UTF-8"):
        changed_components.changed_shared(base, _COMPONENTS, _SHARED, "HEAD")


def test_should_fail_closed_when_a_shared_component_has_no_registered_path(base: Path) -> None:
    # Given: a shared component with an empty path.
    components = ({"component_id": "smoke_harness", "path": ""},)
    # When: the changed shared components are read.
    # Then: the selection refuses instead of skipping it.
    with pytest.raises(BuildError, match="no registered path"):
        changed_components.changed_shared(base, components, _SHARED, "HEAD")


def test_should_fail_closed_when_the_changed_files_cannot_be_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a folder that is no repository, even when the test folder lies inside one.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    # When: the changed shared components are read.
    # Then: the selection refuses instead of assuming that nothing changed.
    with pytest.raises(BuildError, match="Cannot list"):
        changed_components.changed_shared(tmp_path, _COMPONENTS, _SHARED, "HEAD")


def _selected_component_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: set[str], reference: str | None
) -> set[str]:
    """The components a scoped check of one engine selects, with a stubbed change set."""
    registry = repository(tmp_path)
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: tmp_path)
    monkeypatch.setattr(changed_components, "changed_shared", lambda *_args, **_kwargs: changed)
    selected, _scope = execution._selected_components(
        registry, registry.select(None, "rust_educational"), "check", None, reference
    )
    return {row.component_id for row in selected}


def test_should_add_the_shared_rows_when_a_scoped_check_names_a_reference_and_they_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual registry, a scoped selection of one engine and a changed harness.
    # When: the scoped check names a reference and selects its components.
    selected = _selected_component_ids(tmp_path, monkeypatch, {"smoke_harness"}, "main")
    # Then: the harness rows run beside the engine's.
    assert {"smoke_harness", "rust_educational"} <= selected


@pytest.mark.parametrize(
    ("changed", "reference"),
    (
        pytest.param(set(), "main", id="nothing-changed"),
        pytest.param({"smoke_harness"}, None, id="no-reference"),
    ),
)
def test_should_leave_the_shared_rows_out_when_a_scoped_check_has_no_change_or_no_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: set[str], reference: str | None
) -> None:
    # Given: the actual registry, a scoped selection of one engine and the stubbed change set.
    # When: the scoped check selects its components.
    selected = _selected_component_ids(tmp_path, monkeypatch, changed, reference)
    # Then: only the engine's rows run.
    assert "smoke_harness" not in selected
    assert "rust_educational" in selected


def test_should_require_triton_runtime_when_scoped_check_selects_python_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a scoped rust_educational check where changed_shared adds python_pytorch.
    registry = repository(tmp_path)
    checked: list[str] = []

    def record_runtime(_root: Path, engine_id: str) -> Path:
        checked.append(engine_id)
        return tmp_path / f"build/quality/{engine_id}/runtime/bin/python"

    monkeypatch.setattr(bootstrap, "require_engine_runtime", record_runtime)
    monkeypatch.setattr(
        changed_components, "changed_shared", lambda *_args, **_kwargs: {"python_pytorch"}
    )
    # When: _selected_components builds the check plan for that scoped run.
    selected, _scope = execution._selected_components(
        registry, registry.select(None, "rust_educational"), "check", None, "main"
    )
    # Then: python_pytorch uses the pinned python_triton runtime and verifies it before running.
    pytorch = next(row for row in selected if row.component_id == "python_pytorch")
    assert "build/quality/python_triton/runtime/bin/python" in pytorch.gates["test"][0]
    assert checked == ["python_triton"]
    monkeypatch.setattr(
        bootstrap,
        "require_engine_runtime",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("runtime missing")),
    )
    with pytest.raises(BuildError, match="run setup --engine python_triton"):
        execution._selected_components(
            registry, registry.select(None, "rust_educational"), "check", None, "main"
        )
