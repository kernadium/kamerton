"""The standalone Triton runtime installs only from its declared offline package folder."""

import hashlib
import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_build import shared_tools
from kamerton_quality import bootstrap

from tools.quality.tests.shared_tools.shared_tools_support import (
    TRITON_LOCK,
    standalone_triton_checkout,
    use_fixture_git_lookup,
    use_fixture_shared_root,
)

_PACKAGES = "build/setup/python_triton/packages"
_PIP_WHEEL = "pip-26.3-py3-none-any.whl"
_LOCKED_PIP_SHA256 = "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13"
_FIXTURE_WHEEL = b"fixture pip wheel bytes; pip never runs in these tests"


@pytest.fixture
def offline_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_git_lookup: Path
) -> Path:
    """A test-owned Triton activation whose quality lock pins the fixture wheel in the folder."""
    root = standalone_triton_checkout(tmp_path)
    use_fixture_git_lookup(monkeypatch, prepared_git_lookup)
    use_fixture_shared_root(monkeypatch, root)
    # These tests exercise the offline installation after setup stages its packages.
    monkeypatch.setattr(
        "kamerton_build.triton_wheel.rocm_wheel.prepare_packages", lambda *_args: None
    )
    lock = root / shared_tools.QUALITY_LOCK
    fixture_digest = hashlib.sha256(_FIXTURE_WHEEL).hexdigest()
    lock.write_text(lock.read_text().replace(_LOCKED_PIP_SHA256, fixture_digest))
    (root / _PACKAGES).mkdir(parents=True)
    (root / _PACKAGES / _PIP_WHEEL).write_bytes(_FIXTURE_WHEEL)
    return root


def test_should_hash_install_offline_from_declared_folder_when_locked_pip_wheel_is_present(
    offline_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the declared folder holds exactly the locked pip wheel; install seams are captured,
    # so no package is actually installed.
    root = offline_checkout
    commands: list[tuple[str, ...]] = []
    requirements: list[str] = []
    inventories: list[Mapping[str, str]] = []

    def record(command: tuple[str, ...], _root: Path) -> None:
        commands.append(command)
        if "install" in command:
            requirements.append(Path(command[-1]).read_text())

    monkeypatch.setattr(bootstrap, "_run", record)
    monkeypatch.setattr(bootstrap, "_verify_runtime", lambda *_args: None)
    monkeypatch.setattr(
        bootstrap,
        "_verify_inventory",
        lambda _python, _root, expected: inventories.append(expected),
    )
    monkeypatch.setattr(bootstrap, "_stage_engine_git", lambda _folder: None)
    monkeypatch.setattr(bootstrap, "_check_engine_git", lambda _folder: None)
    quality = bootstrap.locked_versions(root / shared_tools.QUALITY_LOCK)
    # When: shared installation creates and verifies the standalone closure.
    bootstrap._bootstrap_engine(root, "python_triton", quality)
    composition = bootstrap._engine_composition(root, "python_triton", quality)
    installation = commands[1]
    # Then: pip reads only the declared folder, with no index and no self-check, and hash-checks
    # the exact pip requirement and the runtime lock.
    offline = {"--no-index", "--disable-pip-version-check", f"--find-links={root / _PACKAGES}"}
    assert offline <= set(installation)
    assert requirements == [composition.installer_requirement]
    assert "pip==26.3" in requirements[0]
    assert f"--hash=sha256:{hashlib.sha256(_FIXTURE_WHEEL).hexdigest()}" in requirements[0]
    assert {"--require-hashes", "--force-reinstall", "--only-binary=:all:", "--no-deps"} <= set(
        installation
    )
    assert str(root / TRITON_LOCK) in installation
    assert str(root / shared_tools.QUALITY_LOCK) not in installation
    assert shared_tools.torch_direct_url(root) not in installation
    assert (
        composition.inputs(root)["quality installer pip"]
        == hashlib.sha256(requirements[0].encode()).hexdigest()
    )
    assert inventories == [composition.versions]


@pytest.mark.parametrize(
    "defect,refusal",
    (
        pytest.param("other-bytes", "has sha256 [0-9a-f]{64}, not the locked", id="wrong-hash"),
        pytest.param("no-wheel", "one pip 26.3 wheel; found 0", id="missing-pip-wheel"),
        pytest.param("no-folder", "one pip 26.3 wheel; found 0", id="missing-package-folder"),
        pytest.param("two-wheels", "one pip 26.3 wheel; found 2", id="second-pip-wheel"),
    ),
)
def test_should_refuse_before_creating_runtime_when_declared_folder_lacks_the_locked_pip_wheel(
    offline_checkout: Path, monkeypatch: pytest.MonkeyPatch, defect: str, refusal: str
) -> None:
    # Given: one defect in the declared folder, and setup commands that must never run.
    root = offline_checkout
    folder = root / _PACKAGES
    if defect == "other-bytes":
        (folder / _PIP_WHEEL).write_bytes(b"a different pip wheel")
    elif defect == "no-wheel":
        (folder / _PIP_WHEEL).unlink()
    elif defect == "two-wheels":
        (folder / "pip-26.3-1-py3-none-any.whl").write_bytes(_FIXTURE_WHEEL)
    else:
        shutil.rmtree(folder)
    monkeypatch.setattr(bootstrap, "_run", lambda *_args: pytest.fail("refused setup ran pip"))
    quality = bootstrap.locked_versions(root / shared_tools.QUALITY_LOCK)
    # When: setup is asked to create the standalone runtime.
    with pytest.raises(RuntimeError, match=refusal):
        bootstrap._bootstrap_engine(root, "python_triton", quality)
    # Then: no environment was completed or linked into the work folder.
    assert not tuple(shared_tools.SHARED_TOOLS_ROOT.rglob(shared_tools.RECORD_NAME))
    assert not (root / "build/quality/python_triton/runtime").is_symlink()


@pytest.mark.parametrize(
    "requirement",
    (
        pytest.param(None, id="no-installer-requirement"),
        pytest.param("pip>=26.3\n", id="floating-installer-requirement"),
    ),
)
def test_should_refuse_offline_source_when_installer_is_not_one_exact_pip_pin(
    tmp_path: Path, requirement: str | None
) -> None:
    # Given: a folder that holds a pip wheel, but no exact hash pin to authenticate it against.
    (tmp_path / _PIP_WHEEL).write_bytes(_FIXTURE_WHEEL)
    # When: the offline source is derived from that installer requirement.
    with pytest.raises(RuntimeError, match="one exact hash-pinned pip requirement"):
        bootstrap._offline_source(tmp_path, requirement)
    # Then: the folder's wheel is left exactly as it was.
    assert (tmp_path / _PIP_WHEEL).read_bytes() == _FIXTURE_WHEEL
