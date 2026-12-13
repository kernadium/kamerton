"""Create-once shared installs, their records and the work-folder locators that reach them."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_build import shared_tools
from kamerton_quality import bootstrap as quality_bootstrap

from tools.quality.tests.shared_tools.shared_tools_support import (
    copy_python_pins,
    install_fixture,
    julia_checkout,
    use_fixture_shared_root,
)

_LOCKS = {"requirements/fixture.lock.txt": "a" * 64}


def _install(lock_inputs: dict[str, str] = _LOCKS) -> shared_tools.Install:
    return shared_tools.Install("fixture-kind", lock_inputs, {"host": "fixture"})


def _accepted(_folder: Path) -> None:
    """A verification step with nothing to check in these fixtures."""


def _writes(name: str, content: str) -> Callable[[Path], None]:
    """A create step that installs one file."""

    def create(folder: Path) -> None:
        (folder / name).write_text(content)

    return create


def _record(folder: Path) -> dict[str, object]:
    document = json.loads((folder / shared_tools.RECORD_NAME).read_bytes())
    assert isinstance(document, dict)
    return document


def test_should_create_once_and_reuse_when_the_same_inputs_are_ensured_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a test-owned shared place and counted create and verify steps.
    shared = use_fixture_shared_root(monkeypatch, tmp_path / "work")
    created: list[Path] = []
    verified: list[Path] = []

    def create(folder: Path) -> None:
        created.append(folder)
        (folder / "tool").write_text("installed")

    # When: the same inputs are ensured twice.
    first = shared_tools.ensure(_install(), create, verified.append)
    second = shared_tools.ensure(_install(), create, verified.append)
    # Then: one install, verified after creation and on reuse, named by its digest.
    assert first == second == shared / "fixture-kind" / str(_install().record()["digest"])[:32]
    assert created == [first] and verified == [first, first]
    assert _record(first) == _install().record()


def test_should_create_a_new_folder_when_lock_inputs_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete install for the current lock.
    use_fixture_shared_root(monkeypatch, tmp_path / "work")
    old = shared_tools.ensure(_install(), _writes("v", "1"), _accepted)
    # When: the lock changes and the new inputs are ensured.
    changed = {"requirements/fixture.lock.txt": "b" * 64}
    new = shared_tools.ensure(_install(changed), _writes("v", "2"), _accepted)
    # Then: a separate folder holds the new install and the old one is unchanged.
    assert new != old and new.parent == old.parent
    assert (old / "v").read_text() == "1" and (new / "v").read_text() == "2"


@pytest.mark.parametrize(
    "failing_step", (pytest.param("create", id="create"), pytest.param("verify", id="verify"))
)
def test_should_leave_no_record_when_installation_does_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    # Given: an install whose create or verify step fails.
    use_fixture_shared_root(monkeypatch, tmp_path / "work")

    def fail(_folder: Path) -> None:
        raise RuntimeError(f"fixture {failing_step} failure")

    create = fail if failing_step == "create" else (lambda _folder: None)
    verify = fail if failing_step == "verify" else (lambda _folder: None)
    # When: the install is ensured.
    with pytest.raises(RuntimeError, match=f"fixture {failing_step} failure"):
        shared_tools.ensure(_install(), create, verify)
    # Then: the folder is never marked complete.
    assert not (_install().folder() / shared_tools.RECORD_NAME).exists()


def test_should_replace_an_unrecorded_folder_when_an_earlier_attempt_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a partial folder left by a stopped attempt (no record, so never used).
    use_fixture_shared_root(monkeypatch, tmp_path / "work")
    partial = _install().folder()
    partial.mkdir(parents=True)
    (partial / "half-written").write_text("partial")
    # When: the install is ensured again.
    folder = shared_tools.ensure(_install(), _writes("tool", "ok"), _accepted)
    # Then: the partial content is gone and a complete install replaces it.
    assert folder == partial
    assert sorted(path.name for path in folder.iterdir()) == [shared_tools.RECORD_NAME, "tool"]


def test_should_refuse_to_touch_a_folder_when_its_record_names_other_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete-looking folder at this name whose record describes something else.
    use_fixture_shared_root(monkeypatch, tmp_path / "work")
    folder = _install().folder()
    folder.mkdir(parents=True)
    (folder / shared_tools.RECORD_NAME).write_text(json.dumps({"kind": "other"}))
    # When: the install is ensured.
    with pytest.raises(shared_tools.SharedToolError, match="different complete install"):
        shared_tools.ensure(_install(), lambda _folder: None, _accepted)
    # Then: the folder and its record survive untouched.
    assert json.loads((folder / shared_tools.RECORD_NAME).read_text()) == {"kind": "other"}


def test_should_install_once_when_two_work_folders_ensure_at_the_same_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a slow first install that is inside its create step.
    use_fixture_shared_root(monkeypatch, tmp_path / "work")
    inside, release = threading.Event(), threading.Event()
    created: list[str] = []

    def create(folder: Path) -> None:
        created.append(threading.current_thread().name)
        inside.set()
        assert release.wait(5)
        (folder / "tool").write_text("installed")

    first = threading.Thread(target=shared_tools.ensure, args=(_install(), create, _accepted))
    first.start()
    assert inside.wait(5)
    # When: a second work folder ensures the same inputs while the first installs.
    results: list[Path] = []
    second = threading.Thread(
        target=lambda: results.append(shared_tools.ensure(_install(), create, _accepted))
    )
    second.start()
    release.set()
    first.join(5)
    second.join(5)
    # Then: the lock makes the second reuse the first's complete install.
    assert len(created) == 1 and results == [_install().folder()]


def test_should_link_and_locate_when_the_locator_names_the_complete_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a work folder and a complete fixture install.
    root = tmp_path / "work"
    root.mkdir()
    use_fixture_shared_root(monkeypatch, root)
    # When: the bootstrap links it and a reader locates it.
    locator = install_fixture(root, "build/quality/tool", _install(), {"bin/tool": b"x"})
    located = shared_tools.locate(root, "build/quality/tool", "fixture-kind", _LOCKS)
    # Then: readers keep the work-folder path, which resolves into the shared place.
    assert located == locator == root / "build/quality/tool"
    assert located.is_symlink() and (located / "bin/tool").read_bytes() == b"x"


def test_should_refuse_an_install_inside_the_work_folder_when_linking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an older in-folder install at the locator path.
    root = tmp_path / "work"
    (root / ".venv/bin").mkdir(parents=True)
    use_fixture_shared_root(monkeypatch, root)
    folder = shared_tools.ensure(_install(), lambda _folder: None, _accepted)
    # When: the bootstrap tries to link the shared install there.
    with pytest.raises(shared_tools.SharedToolError, match="install inside the work folder"):
        shared_tools.link(root, ".venv", folder)
    # Then: the in-folder install is left for the operator to move aside.
    assert (root / ".venv/bin").is_dir() and not (root / ".venv").is_symlink()


def test_should_repoint_a_stale_locator_when_a_new_install_is_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a locator naming the install of an older lock.
    root = tmp_path / "work"
    root.mkdir()
    use_fixture_shared_root(monkeypatch, root)
    old = shared_tools.ensure(_install(), lambda _folder: None, _accepted)
    shared_tools.link(root, ".venv", old)
    new = shared_tools.ensure(_install({"lock": "c" * 64}), lambda _folder: None, _accepted)
    # When: the bootstrap links the new install.
    shared_tools.link(root, ".venv", new)
    # Then: the locator names the new install and the old install still exists.
    assert (root / ".venv").readlink() == new and old.is_dir()


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("in-folder", id="in-folder-install"),
        pytest.param("outside", id="outside-shared-kind"),
        pytest.param("unrecorded", id="incomplete-install"),
        pytest.param("tampered", id="record-digest-differs"),
        pytest.param("other-locks", id="other-lock-inputs"),
        pytest.param("redirected-parent", id="redirected-parent"),
    ),
)
def test_should_refuse_to_locate_when_the_locator_is_not_a_complete_current_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: one defect in the locator, its target or the target's record.
    root = tmp_path / "work"
    root.mkdir()
    use_fixture_shared_root(monkeypatch, root)
    folder = shared_tools.ensure(_install(), lambda _folder: None, _accepted)
    lock_inputs = _LOCKS
    if defect == "in-folder":
        (root / "build/quality/tool").mkdir(parents=True)
    elif defect == "outside":
        elsewhere = tmp_path / "elsewhere" / folder.name
        shutil.copytree(folder, elsewhere)
        (root / "build/quality").mkdir(parents=True)
        (root / "build/quality/tool").symlink_to(elsewhere)
    elif defect == "redirected-parent":
        (tmp_path / "redirected/quality").mkdir(parents=True)
        (root / "build").symlink_to(tmp_path / "redirected")
        (tmp_path / "redirected/quality/tool").symlink_to(folder)
    else:
        shared_tools.link(root, "build/quality/tool", folder)
        record = folder / shared_tools.RECORD_NAME
        if defect == "unrecorded":
            record.unlink()
        elif defect == "tampered":
            record.write_bytes(record.read_bytes().replace(b"fixture-kind", b"fixture-kinD"))
        else:
            lock_inputs = {"requirements/fixture.lock.txt": "d" * 64}
    # When: a reader locates the install.
    with pytest.raises(shared_tools.SharedToolError):
        # Then: it refuses instead of using an unauthenticated tool.
        shared_tools.locate(root, "build/quality/tool", "fixture-kind", lock_inputs)


def test_should_put_the_work_depot_first_when_julia_depots_are_located(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the checkout's Julia projects and a complete fixture depot behind its locator.
    root = tmp_path / "work"
    julia_checkout(root)
    use_fixture_shared_root(monkeypatch, root)
    install = shared_tools.Install("julia-depot", shared_tools.julia_lock_inputs(root), {})
    install_fixture(root, shared_tools.JULIA_SHARED_DEPOT, install, {"packages/.keep": b""})
    # When: a Julia child's depot path is formed.
    depots = shared_tools.julia_depot_path(root).split(":")
    # Then: Julia writes only to the work folder's depot and reads packages from the shared one.
    assert depots == [str(root / shared_tools.JULIA_WORK_DEPOT), str(install.folder())]
    assert (root / shared_tools.JULIA_WORK_DEPOT).is_dir()
    assert any(name.endswith("LocalPreferences.toml") for name in install.lock_inputs)


def test_should_refuse_julia_depots_when_no_shared_depot_is_linked(tmp_path: Path) -> None:
    # Given: a work folder with the registered Julia projects but no shared depot locator.
    root = tmp_path / "work"
    julia_checkout(root)
    # When: a Julia child's depot path is formed.
    with pytest.raises(shared_tools.SharedToolError, match="not a shared-tools locator"):
        shared_tools.julia_depot_path(root)
    # Then: no work depot is created for an unusable configuration.
    assert not (root / shared_tools.JULIA_WORK_DEPOT).exists()


def test_should_pin_the_torch_wheel_by_hash_when_pylock_has_a_torch_row(tmp_path: Path) -> None:
    # Given: a pylock.toml with another package before the torch row.
    (tmp_path / "pylock.toml").write_text(
        '[[packages]]\nname = "numpy"\n\n'
        '[[packages]]\nname = "torch"\nurl = "https://example.invalid/torch.whl"\n'
        f'sha256 = "{"b" * 64}"\n'
    )
    # When: the Torch direct URL is read.
    url = shared_tools.torch_direct_url(tmp_path)
    # Then: it is the torch row's URL with its hash.
    assert url == "https://example.invalid/torch.whl#sha256=" + "b" * 64


def test_should_fail_bootstrap_naming_pylock_when_it_has_no_torch_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the checkout's pins, but a pylock.toml without a torch row.
    copy_python_pins(tmp_path, shared_tools.QUALITY_LOCK)
    (tmp_path / "pylock.toml").write_text('[[packages]]\nname = "numpy"\n')
    use_fixture_shared_root(monkeypatch, tmp_path)
    # When: the bootstrap command runs.
    status = quality_bootstrap.main(["--repository-root", str(tmp_path)])
    # Then: it fails with a message naming pylock.toml instead of a StopIteration traceback.
    assert status == 1
    assert capsys.readouterr().err == (
        "bootstrap failed: pylock.toml has no torch package row to pin the Torch wheel\n"
    )
    assert not (tmp_path / ".venv").exists()


def test_should_match_raw_project_sha256_when_julia_project_has_no_syntax_table(
    tmp_path: Path,
) -> None:
    # Given: a Julia checkout whose Project.toml files carry no [syntax] table.
    root = tmp_path / "work"
    julia_checkout(root)
    # When: julia_lock_inputs hashes every registered Julia project file.
    inputs = shared_tools.julia_lock_inputs(root)
    # Then: every Project.toml digest matches its exact raw SHA-256 byte-for-byte.
    project_keys = [key for key in inputs if key.endswith("/Project.toml")]
    assert project_keys
    for relative in project_keys:
        raw_sha256 = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert inputs[relative] == raw_sha256


@pytest.mark.parametrize(
    "placement",
    (
        pytest.param("commented-middle", id="commented-before-deps"),
        pytest.param("bare-middle", id="bare-before-deps"),
        pytest.param("between-tables", id="between-deps-and-weakdeps"),
        pytest.param("eof", id="appended-at-eof"),
        pytest.param("before-commented-next", id="before-commented-next-section"),
    ),
)
def test_should_keep_julia_depot_key_unchanged_when_only_syntax_table_is_added_or_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    # Given: a linked Julia shared depot built from Project.toml files without [syntax].
    root = tmp_path / "work"
    julia_checkout(root)
    use_fixture_shared_root(monkeypatch, root)
    baseline_inputs = shared_tools.julia_lock_inputs(root)
    install = shared_tools.Install("julia-depot", baseline_inputs, {})
    install_fixture(root, shared_tools.JULIA_SHARED_DEPOT, install, {"packages/.keep": b""})
    project_path = root / "src/julia/Kamerton/Project.toml"
    original = project_path.read_text(encoding="utf-8")
    if placement == "before-commented-next":
        original = original.replace("[deps]\n", "# Package dependencies\n[deps]\n", 1)
        project_path.write_text(original, encoding="utf-8")
        baseline_inputs = shared_tools.julia_lock_inputs(root)
        install = shared_tools.Install("julia-depot", baseline_inputs, {})
        install_fixture(root, shared_tools.JULIA_SHARED_DEPOT, install, {"packages/.keep": b""})
    # When: a [syntax] table is inserted and its julia_version value is later edited.
    for version in ("1.13.3", "1.13.4"):
        if placement == "commented-middle":
            updated = original.replace(
                "[deps]\n",
                "# CoverageTools syntax version\n"
                "[syntax]\n"
                f'julia_version = "{version}"\n\n'
                "[deps]\n",
                1,
            )
        elif placement == "bare-middle":
            updated = original.replace(
                "[deps]\n", f'[syntax]\njulia_version = "{version}"\n\n[deps]\n', 1
            )
        elif placement == "between-tables":
            updated = original.replace(
                "[weakdeps]\n", f'[syntax]\njulia_version = "{version}"\n\n[weakdeps]\n', 1
            )
        elif placement == "eof":
            updated = original + f'\n[syntax]\njulia_version = "{version}"\n'
        else:
            updated = original.replace(
                "# Package dependencies\n[deps]\n",
                f'[syntax]\njulia_version = "{version}"\n\n# Package dependencies\n[deps]\n',
                1,
            )
        project_path.write_text(updated, encoding="utf-8")
        observed_inputs = shared_tools.julia_lock_inputs(root)
        located = shared_tools.locate(
            root, shared_tools.JULIA_SHARED_DEPOT, "julia-depot", observed_inputs
        )
        # Then: the depot key stays identical and the existing shared depot locates cleanly.
        assert observed_inputs == baseline_inputs
        assert located == root / shared_tools.JULIA_SHARED_DEPOT


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("deps", id="project-deps-changed"),
        pytest.param("compat", id="project-compat-changed"),
        pytest.param("manifest", id="manifest-changed"),
    ),
)
def test_should_change_julia_depot_key_when_dependency_or_compat_inputs_change(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a Julia checkout with a [syntax] table present in Project.toml.
    root = tmp_path / "work"
    julia_checkout(root)
    project_path = root / "src/julia/Kamerton/Project.toml"
    manifest_path = root / "src/julia/Kamerton/Manifest.toml"
    original = project_path.read_text(encoding="utf-8")
    project_path.write_text(
        original.replace("[deps]\n", '[syntax]\njulia_version = "1.13.3"\n\n[deps]\n', 1),
        encoding="utf-8",
    )
    baseline = shared_tools.julia_lock_inputs(root)
    # When: a real package dependency, compat pin, or Manifest.toml entry changes.
    if mutation == "deps":
        project_path.write_text(
            project_path.read_text(encoding="utf-8").replace(
                "[deps]\n", '[deps]\nDates = "ade2ca70-3891-5945-98fb-dc099432e06a"\n', 1
            ),
            encoding="utf-8",
        )
    elif mutation == "compat":
        project_path.write_text(
            project_path.read_text(encoding="utf-8").replace('SHA = "=1.0.0"', 'SHA = "=1.0.1"', 1),
            encoding="utf-8",
        )
    else:
        manifest_path.write_text(
            manifest_path.read_text(encoding="utf-8") + "\n# lock changed\n", encoding="utf-8"
        )
    # Then: julia_lock_inputs produces a different digest so the stale depot is refused.
    assert shared_tools.julia_lock_inputs(root) != baseline


@pytest.mark.parametrize(
    ("case", "expected_pattern"),
    (
        pytest.param(
            "dotted-syntax",
            r"write syntax as one \[syntax\] table",
            id="non-table-dotted-syntax",
        ),
        pytest.param("malformed-toml", "invalid Julia project TOML", id="malformed-toml"),
        pytest.param("symlink", "must be a regular file", id="symlink-project-toml"),
    ),
)
def test_should_fail_closed_when_julia_project_syntax_cannot_be_stripped_safely(
    tmp_path: Path, case: str, expected_pattern: str
) -> None:
    # Given: a Julia Project.toml that uses non-table syntax, invalid TOML, or a symlink.
    root = tmp_path / "work"
    julia_checkout(root)
    project_path = root / "src/julia/Kamerton/Project.toml"
    if case == "dotted-syntax":
        project_path.write_text(
            'syntax.julia_version = "1.13.3"\n' + project_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    elif case == "malformed-toml":
        project_path.write_text("[syntax\njulia_version = 1.13.3\n", encoding="utf-8")
    else:
        target = tmp_path / "outside-project.toml"
        target.write_bytes(project_path.read_bytes())
        project_path.unlink()
        project_path.symlink_to(target)
    # When: julia_lock_inputs computes the depot lock digest.
    # Then: every unsafe or ambiguous Project.toml fails closed with its exact SharedToolError.
    with pytest.raises(shared_tools.SharedToolError, match=expected_pattern):
        shared_tools.julia_lock_inputs(root)
