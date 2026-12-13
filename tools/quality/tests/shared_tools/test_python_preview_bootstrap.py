"""Closed, hash-locked preview SDK setup, without installs or device claims."""

import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_build import shared_tools
from kamerton_quality import bootstrap

from tools.quality.tests.shared_tools.shared_tools_support import (
    copy_python_pins,
    install_fixture,
    standalone_triton_checkout,
    use_fixture_git_lookup,
    use_fixture_shared_root,
)

_JAX_LOCK = "requirements/python_jax-rocm-runtime.lock.txt"
_TRITON_LOCK = "requirements/python_triton-rocm-runtime.lock.txt"


@pytest.fixture(autouse=True)
def _checkout_metadata(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[4]
    for relative in (
        "spec/quality-gates.json",
        "spec/engines.json",
        ".python-version",
        "pylock.toml",
    ):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)


@pytest.fixture
def standalone_checkout(tmp_path: Path) -> Path:
    return standalone_triton_checkout(tmp_path)


@pytest.mark.parametrize(
    "command", (pytest.param("python", id="text"), pytest.param(b"python", id="bytes"))
)
def test_should_preserve_other_lookups_when_fixture_git_host_is_selected(
    monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path, command: str | bytes
) -> None:
    # Given: a captured resolver with explicit nondefault mode and path arguments.
    calls: list[tuple[str | bytes, int, str | bytes | None]] = []

    def original(cmd: str | bytes, mode: int = 1, path: str | bytes | None = None) -> str | bytes:
        calls.append((cmd, mode, path))
        return cmd

    monkeypatch.setattr(shutil, "which", original)
    use_fixture_git_lookup(monkeypatch, prepared_git_lookup)
    # When: a caller uses either supported command spelling and keyword arguments.
    assert shutil.which(cmd=command, mode=4, path="closed-path") == command
    assert shutil.which("git") == str(prepared_git_lookup)
    assert shutil.which(b"git") == bytes(prepared_git_lookup)
    # Then: only Git is selected specially; other lookups retain their arguments and result.
    assert calls == [(command, 4, "closed-path")]


@pytest.mark.parametrize(
    "engine,lock,count",
    (
        pytest.param("python_jax", "python_jax-rocm-runtime.lock.txt", 7, id="jax-sdk"),
        pytest.param("python_iree", "python_iree-runtime.lock.txt", 3, id="iree-sdk"),
    ),
)
def test_should_require_exact_sdk_inventory_when_preview_lock_is_selected(
    engine: str, lock: str, count: int
) -> None:
    # Given: the retained installed-stack lock selected by preview registration.
    root = Path(__file__).resolve().parents[4]
    # When: the actual SDK lock is parsed.
    actual = bootstrap.engine_locked_versions(root / "requirements" / lock, engine)
    # Then: no floating, extra or inherited runtime version is accepted.
    assert len(actual) == count
    assert actual["ml-dtypes"] == "0.7.0"


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("extra", id="extra"),
        pytest.param("unhashed", id="unhashed"),
        pytest.param("duplicate", id="duplicate"),
    ),
)
def test_should_reject_sdk_lock_when_closed_inventory_is_changed(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a changed copy of the exact JAX lock in this test's private folder.
    root = Path(__file__).resolve().parents[4]
    source = (root / "requirements/python_jax-rocm-runtime.lock.txt").read_text()
    changed = {
        "extra": source + "unadmitted==1\n",
        "unhashed": source.replace("    --hash=sha256:", "    # unhashed=", 1),
        "duplicate": source + source,
    }[mutation]
    lock = tmp_path / "sdk.lock.txt"
    lock.write_text(changed)
    # When: bootstrap parses the selected lock.
    with pytest.raises(RuntimeError, match="engine SDK lock"):
        bootstrap.engine_locked_versions(lock, "python_jax")
    # Then: the original lock is not changed or accepted through residue.
    assert lock.read_text() == changed


def test_should_leave_quality_runtime_untouched_when_no_sdk_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual registry, but an empty explicit SDK selection.

    def unexpected_setup(*_arguments: object) -> None:
        pytest.fail("an unselected SDK host must not be bootstrapped")

    monkeypatch.setattr(bootstrap, "_bootstrap_engine", unexpected_setup)
    # When: bootstrap selects preview SDK hosts.
    bootstrap._bootstrap_python_engines(tmp_path, {}, ())
    # Then: no engine runtime output exists.
    assert not (tmp_path / "build").exists()


def test_should_reject_redirected_runtime_when_parent_is_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a selected SDK destination with an existing redirected parent.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "build").symlink_to(elsewhere, target_is_directory=True)
    monkeypatch.setattr(bootstrap, "engine_locked_versions", lambda *_args: {})
    # When: bootstrap checks the complete runtime path before creating a venv.
    with pytest.raises(RuntimeError, match="must be a real folder in the work folder"):
        bootstrap._bootstrap_engine(tmp_path, "python_jax", {})
    # Then: setup never writes into the redirected destination.
    assert not tuple(elsewhere.iterdir())


def test_should_reject_missing_git_when_sdk_source_authentication_is_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: no existing host Git locator.
    monkeypatch.setattr(shutil, "which", lambda _tool: None)
    # When: bootstrap prepares the SDK's closed command path.
    with pytest.raises(RuntimeError, match="requires the existing Git host"):
        bootstrap._stage_engine_git(tmp_path)
    # Then: no fallback or synthetic Git executable is installed.
    assert not (tmp_path / "bin").exists()


def test_should_stage_only_selected_host_when_sdk_git_locator_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an actual executable host and an otherwise empty SDK bin directory.
    host = tmp_path / "actual-git"
    host.write_text("fixture executable identity")
    host.chmod(0o700)
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    monkeypatch.setattr(shutil, "which", lambda _tool: str(host))
    # When: bootstrap stages the closed command locator twice.
    bootstrap._stage_engine_git(runtime)
    bootstrap._stage_engine_git(runtime)
    # Then: exactly that regular executable is referenced, without replacement.
    assert (runtime / "bin/git").resolve(strict=True) == host
    assert host.read_text() == "fixture executable identity"


def test_should_refuse_without_staging_when_a_reused_runtime_lacks_its_git_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an actual Git host and a complete runtime whose Git locator has gone.
    host = tmp_path / "actual-git"
    host.write_text("fixture executable identity")
    host.chmod(0o700)
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    monkeypatch.setattr(shutil, "which", lambda _tool: str(host))
    # When: reuse checks the runtime's Git locator.
    with pytest.raises(RuntimeError, match="not the selected symlink"):
        bootstrap._check_engine_git(runtime)
    # Then: the check created nothing inside the complete install.
    assert not (runtime / "bin/git").is_symlink() and not (runtime / "bin/git").exists()


def test_should_verify_merged_inventory_when_selected_sdk_is_bootstrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a selected SDK, a fixture shared place and captured setup seams, without pip.
    copy_python_pins(tmp_path, shared_tools.QUALITY_LOCK, _JAX_LOCK)
    shared = use_fixture_shared_root(monkeypatch, tmp_path)
    observed: list[tuple[str, ...]] = []
    inventories: list[Mapping[str, str]] = []
    monkeypatch.setattr(bootstrap, "engine_locked_versions", lambda *_args: {"jax": "0.11.1"})
    monkeypatch.setattr(bootstrap, "_run", lambda command, _root: observed.append(command))
    monkeypatch.setattr(bootstrap, "_verify_runtime", lambda *_args: None)
    monkeypatch.setattr(
        bootstrap,
        "_verify_inventory",
        lambda _python, _root, expected: inventories.append(expected),
    )
    monkeypatch.setattr(bootstrap, "_git_host", lambda: Path("/fixture/git"))
    git_steps: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        bootstrap, "_stage_engine_git", lambda folder: git_steps.append(("stage", folder))
    )
    monkeypatch.setattr(
        bootstrap, "_check_engine_git", lambda folder: git_steps.append(("check", folder))
    )
    # When: the existing SDK bootstrap installs and checks its exact selected locks.
    bootstrap._bootstrap_engine(tmp_path, "python_jax", {"numpy": "2.5.2"})
    # Then: one shared install from both hash locks, checked, then linked into the work folder.
    runtime = (tmp_path / "build/quality/python_jax/runtime").readlink()
    assert runtime.parent == shared / "python-runtime"
    assert git_steps == [("stage", runtime), ("check", runtime)]
    creation, installation, check = observed
    assert creation[1:] == ("-m", "venv", str(runtime))
    assert "--require-hashes" in installation and "--no-deps" in installation
    assert "--no-index" not in installation
    assert str(tmp_path / "requirements/quality.lock.txt") in installation
    assert str(tmp_path / "requirements/python_jax-rocm-runtime.lock.txt") in installation
    assert check == (str(runtime / "bin/python"), "-m", "pip", "check")
    assert inventories == [{"numpy": "2.5.2", "jax": "0.11.1"}]


def _installed_runtime(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copy_python_pins(root, shared_tools.QUALITY_LOCK, _JAX_LOCK)
    use_fixture_shared_root(monkeypatch, root)
    install = shared_tools.Install(
        "python-runtime",
        shared_tools.python_lock_inputs(root, shared_tools.QUALITY_LOCK, _JAX_LOCK),
        {"python": "fixture"},
    )
    locator = install_fixture(
        root, "build/quality/python_jax/runtime", install, {"bin/python": b"interpreter fixture"}
    )
    return locator / "bin/python"


def test_should_authenticate_without_setup_when_existing_sdk_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an installed shared SDK behind its locator and exact locked version projections.
    python = _installed_runtime(tmp_path, monkeypatch)
    inventories: list[Mapping[str, str]] = []
    monkeypatch.setattr(bootstrap, "locked_versions", lambda _path: {"numpy": "2.5.2"})
    monkeypatch.setattr(bootstrap, "engine_locked_versions", lambda *_arguments: {"jax": "0.11.1"})
    monkeypatch.setattr(bootstrap, "_verify_runtime", lambda *_arguments: None)
    monkeypatch.setattr(
        bootstrap,
        "_verify_inventory",
        lambda _python, _root, expected: inventories.append(expected),
    )

    def unexpected_setup(*_arguments: object) -> None:
        pytest.fail("coverage authentication must not perform bootstrap")

    monkeypatch.setattr(bootstrap, "_run", unexpected_setup)
    # When: collection requires the existing SDK host.
    actual = bootstrap.require_engine_runtime(tmp_path, "python_jax")
    # Then: both locks are authenticated without installing or replacing the interpreter.
    assert actual == python
    assert inventories == [{"numpy": "2.5.2", "jax": "0.11.1"}]
    assert python.read_bytes() == b"interpreter fixture"


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("changed-lock", id="engine-lock-changed-after-install"),
        pytest.param("in-folder", id="install-inside-the-work-folder"),
    ),
)
def test_should_refuse_runtime_when_the_locator_is_not_the_current_shared_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: a runtime installed for an older engine lock, or one inside the work folder.
    if defect == "changed-lock":
        _installed_runtime(tmp_path, monkeypatch)
        lock = tmp_path / _JAX_LOCK
        lock.write_text(lock.read_text() + "# changed after install\n")
    else:
        copy_python_pins(tmp_path, shared_tools.QUALITY_LOCK, _JAX_LOCK)
        (tmp_path / "build/quality/python_jax/runtime/bin").mkdir(parents=True)
        (tmp_path / "build/quality/python_jax/runtime/bin/python").write_bytes(b"in folder")
    monkeypatch.setattr(bootstrap, "locked_versions", lambda _path: {})
    monkeypatch.setattr(bootstrap, "engine_locked_versions", lambda *_arguments: {})
    # When: collection requires the SDK host.
    with pytest.raises(shared_tools.SharedToolError):
        # Then: it refuses rather than running an unauthenticated interpreter.
        bootstrap.require_engine_runtime(tmp_path, "python_jax")


def test_should_reject_redirected_host_when_existing_sdk_is_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an SDK parent redirected outside its ordinary repository-local root.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "build").symlink_to(elsewhere, target_is_directory=True)
    monkeypatch.setattr(bootstrap, "locked_versions", lambda _path: {})
    monkeypatch.setattr(bootstrap, "engine_locked_versions", lambda *_arguments: {})
    # When: coverage authenticates the existing destination rather than setting it up.
    with pytest.raises(RuntimeError, match="must be a real folder in the work folder"):
        bootstrap.require_engine_runtime(tmp_path, "python_jax")
    # Then: the redirected location remains empty.
    assert not tuple(elsewhere.iterdir())


def test_should_refuse_unknown_engine_before_reading_quality_lock_when_runtime_is_required(
    tmp_path: Path,
) -> None:
    # Given: an unsupported native engine selection and no quality lock to read.
    root = tmp_path
    # When: read-only runtime admission receives the unsupported identity.
    with pytest.raises(KeyError, match="unknown-engine"):
        bootstrap.require_engine_runtime(root, "unknown-engine")
    # Then: the selected registry mapping refusal precedes quality lock access or setup.
    assert not (root / "requirements/quality.lock.txt").exists()
    assert not (root / "build").exists()


def test_should_bind_only_consumed_records_when_standalone_runtime_is_composed(
    standalone_checkout: Path,
) -> None:
    # Given: a test-owned activation and the actual standalone runtime plus installer pins.
    root = standalone_checkout
    composition = bootstrap._engine_composition(
        root, "python_triton", bootstrap.locked_versions(root / shared_tools.QUALITY_LOCK)
    )
    before = composition.inputs(root)
    # When: only unused quality Torch and pylock data change.
    quality = root / shared_tools.QUALITY_LOCK
    quality.write_text(quality.read_text().replace("torch==2.15.0+cpu", "torch==0.0"))
    (root / "pylock.toml").write_text("unused by standalone")
    after = bootstrap._engine_composition(root, "python_triton", bootstrap.locked_versions(quality))
    # Then: only the runtime28 plus exact installer remain, with no CPU Torch input.
    assert composition.locks == (_TRITON_LOCK,)
    expected = bootstrap.engine_locked_versions(root / _TRITON_LOCK, "python_triton")
    assert composition.versions == {**expected, "pip": "26.3"}
    assert composition.versions["torch"] == "2.15.0+rocm10.2.0"
    assert after.inputs(root) == before and after.versions == composition.versions
    assert "pylock.toml torch" not in before and shared_tools.QUALITY_LOCK not in before


@pytest.mark.parametrize(
    "changed",
    (pytest.param("runtime", id="runtime-lock"), pytest.param("installer", id="installer-record")),
)
def test_should_authenticate_then_refuse_changed_inputs_when_standalone_runtime_is_reused(
    standalone_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared_git_lookup: Path,
    changed: str,
) -> None:
    # Given: a complete test-owned install and captured read-only inventory authentication.
    root = standalone_checkout
    use_fixture_git_lookup(monkeypatch, prepared_git_lookup)
    use_fixture_shared_root(monkeypatch, root)
    composition = bootstrap._engine_composition(
        root, "python_triton", bootstrap.locked_versions(root / shared_tools.QUALITY_LOCK)
    )
    locator = install_fixture(
        root,
        "build/quality/python_triton/runtime",
        shared_tools.Install("python-runtime", composition.inputs(root), {"python": "fixture"}),
        {"bin/python": b"not executed"},
    )
    bootstrap._stage_engine_git(locator)
    inventories: list[Mapping[str, str]] = []
    monkeypatch.setattr(bootstrap, "_verify_runtime", lambda *_args: None)
    monkeypatch.setattr(
        bootstrap,
        "_verify_inventory",
        lambda _python, _root, expected: inventories.append(expected),
    )
    monkeypatch.setattr(
        bootstrap, "_run", lambda *_args: pytest.fail("read-only reuse performed setup")
    )
    # When: unchanged reuse succeeds, then one consumed record changes.
    assert bootstrap.require_engine_runtime(root, "python_triton") == locator / "bin/python"
    path = root / (_TRITON_LOCK if changed == "runtime" else shared_tools.QUALITY_LOCK)
    payload = path.read_text()
    path.write_text(
        payload + "# changed\n"
        if changed == "runtime"
        else payload.replace(
            "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13", "0" * 64
        )
    )
    # Then: exact selected input identity refuses rather than reinstalling or accepting stale state.
    with pytest.raises(shared_tools.SharedToolError, match="other lock files"):
        bootstrap.require_engine_runtime(root, "python_triton")
    assert inventories == [composition.versions]


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("source", id="different-lock-source"),
        pytest.param("pip", id="runtime-declares-installer"),
        pytest.param("missing", id="installer-missing"),
    ),
)
def test_should_refuse_ambiguous_installer_when_standalone_composition_is_requested(
    standalone_checkout: Path, defect: str
) -> None:
    # Given: one invalid standalone source or installer declaration in an owned checkout.
    root = standalone_checkout
    quality = bootstrap.locked_versions(root / shared_tools.QUALITY_LOCK)
    if defect == "source":
        path = root / "spec/quality-gates.json"
        path.write_text(path.read_text().replace(_TRITON_LOCK, shared_tools.QUALITY_LOCK))
    elif defect == "pip":
        path = root / _TRITON_LOCK
        path.write_text(path.read_text() + bootstrap._installer_requirement(root, quality))
    else:
        path = root / shared_tools.QUALITY_LOCK
        path.write_text(path.read_text().replace("pip==", "other-installer=="))
    # When: the composition is selected without creating an environment.
    with pytest.raises(RuntimeError, match="standalone"):
        bootstrap._engine_composition(root, "python_triton", quality)
    # Then: no install or runtime locator was created.
    assert not (root / "build").exists()
