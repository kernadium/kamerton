"""Behavior tests for the exact offline quality bootstrap."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from kamerton_quality import bootstrap as quality_bootstrap

from tools.quality.tests.shared_tools.shared_tools_support import use_fixture_shared_root

_LOCKED_DISTRIBUTION_COUNT = 39


@pytest.fixture(autouse=True)
def _native_pins(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[4]
    for relative in (".python-version", "pylock.toml"):
        shutil.copyfile(root / relative, tmp_path / relative)


def test_should_parse_exact_inventory_when_quality_lock_is_pinned() -> None:
    # Given: the repository's fully pinned quality lock
    root = Path(__file__).resolve().parents[4]
    lock_path = root / "requirements/quality.lock.txt"
    # When: the locked distribution versions are parsed
    inventory = quality_bootstrap.locked_versions(lock_path)
    # Then: the inventory contains every expected exact version
    assert len(inventory) == _LOCKED_DISTRIBUTION_COUNT
    assert inventory["pip"] == "26.3"
    assert inventory["numpy"] == "2.5.5"
    assert inventory["setuptools"] == "84.2.1"
    assert inventory["torch"] == "2.15.0+cpu"


def test_should_reject_lock_when_unhashed_residue_is_present(tmp_path: Path) -> None:
    # Given: a lock containing an unhashed floating requirement
    lock_path = tmp_path / "quality.lock.txt"
    lock_path.write_text("floating-package\n", encoding="utf-8")
    # When: the malformed lock is parsed
    with pytest.raises(RuntimeError, match="exact 39-distribution"):
        # Then: parsing rejects the non-exact inventory
        quality_bootstrap.locked_versions(lock_path)


def test_should_remove_ambient_pip_state_when_environment_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: ambient pip and Python variables mixed with a safe fixture variable
    monkeypatch.setenv("PIP_INDEX_URL", "https://untrusted.invalid")
    monkeypatch.setenv("PYTHONPATH", "untrusted")
    monkeypatch.setenv("PRESERVED_FIXTURE", "yes")
    # When: the bootstrap subprocess environment is constructed
    environment = quality_bootstrap._environment()
    # Then: unsafe ambient state is removed while unrelated state is preserved
    assert "PIP_INDEX_URL" not in environment
    assert "PYTHONPATH" not in environment
    assert environment["PRESERVED_FIXTURE"] == "yes"
    assert environment["PIP_CONFIG_FILE"]


@pytest.mark.parametrize(
    "observed_version",
    [pytest.param([3, 14, 8], id="patch-8"), pytest.param([3, 14, 10], id="patch-10")],
)
def test_should_accept_runtime_when_cpython_minor_version_matches_with_any_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed_version: list[int]
) -> None:
    # Given: a runtime probe reporting the pinned CPython minor version with some patch
    observed = json.dumps(["CPython", observed_version])
    monkeypatch.setattr(quality_bootstrap, "_probe", lambda *_args: observed)
    # When: the virtual-environment runtime is verified
    quality_bootstrap._verify_runtime(tmp_path / "python", tmp_path)
    # Then: the runtime is accepted, because the patch is recorded, not enforced
    assert observed.startswith('["CPython"')


@pytest.mark.parametrize(
    "observed",
    [
        pytest.param(["CPython", [3, 13, 9]], id="older-minor"),
        pytest.param(["CPython", [3, 15, 0]], id="newer-minor"),
        pytest.param(["PyPy", [3, 14, 8]], id="foreign-implementation"),
    ],
)
def test_should_reject_runtime_when_virtual_environment_has_another_minor_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: list[object]
) -> None:
    # Given: a runtime probe reporting another CPython minor version or implementation
    monkeypatch.setattr(quality_bootstrap, "_probe", lambda *_args: json.dumps(observed))
    # When: the stale virtual-environment runtime is verified
    with pytest.raises(RuntimeError, match="stale virtual environment runtime"):
        # Then: runtime verification reports the stale environment
        quality_bootstrap._verify_runtime(tmp_path / "python", tmp_path)


def test_should_refuse_a_patch_pin_when_the_pin_file_names_three_parts(tmp_path: Path) -> None:
    # Given: a pin file that names a patch, which the minor-version rule rejects
    (tmp_path / ".python-version").write_text("3.14.8\n")
    # When: the expected interpreter is read
    with pytest.raises(RuntimeError, match="minor version only"):
        # Then: the pin is refused instead of enforcing a patch version
        quality_bootstrap._expected_python(tmp_path)


def test_should_accept_inventory_when_installed_set_equals_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an installed distribution set equal to the expected lock
    expected = {"example-package": "1.2.3"}
    serialized = json.dumps([{"name": "Example_Package", "version": "1.2.3"}])
    monkeypatch.setattr(quality_bootstrap, "_probe", lambda *_args: serialized)
    # When: the installed inventory is verified
    quality_bootstrap._verify_inventory(tmp_path / "python", tmp_path, expected)
    # Then: the matching inventory is accepted unchanged
    assert expected == {"example-package": "1.2.3"}


def test_should_reject_inventory_when_extra_distribution_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an installed distribution absent from the expected lock
    serialized = json.dumps([{"name": "extra", "version": "1"}])
    monkeypatch.setattr(quality_bootstrap, "_probe", lambda *_args: serialized)
    # When: the extra distribution is verified against an empty inventory
    with pytest.raises(RuntimeError, match="inventory differs"):
        # Then: inventory verification reports the mismatch
        quality_bootstrap._verify_inventory(tmp_path / "python", tmp_path, {})


def test_should_raise_when_bootstrap_subprocess_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a bootstrap subprocess result with a nonzero exit status
    failed: subprocess.CompletedProcess[bytes] = subprocess.CompletedProcess(("fixture",), 7)
    monkeypatch.setattr(
        "kamerton_quality.bootstrap.subprocess.run", lambda *_args, **_kwargs: failed
    )
    # When: the failed bootstrap command is evaluated
    with pytest.raises(RuntimeError, match="bootstrap command exited"):
        # Then: command execution reports the bootstrap failure
        quality_bootstrap._run(("fixture",), tmp_path)


def test_should_return_failure_when_repository_lock_is_missing(tmp_path: Path) -> None:
    # Given: bootstrap arguments naming a repository without its quality lock
    arguments = ["--repository-root", str(tmp_path)]
    # When: the bootstrap command-line entry point runs
    exit_code = quality_bootstrap.main(arguments)
    # Then: the missing lock produces a failure exit code
    assert exit_code == 1


def test_should_return_probe_output_when_subprocess_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a successful probe subprocess with captured standard output
    completed: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
        ("fixture",), 0, stdout="observed\n"
    )
    monkeypatch.setattr(
        "kamerton_quality.bootstrap.subprocess.run",
        lambda *_args, **_kwargs: completed,
    )
    # When: the probe helper executes the command
    output = quality_bootstrap._probe(("fixture",), tmp_path)
    # Then: the probe returns the subprocess output verbatim
    assert output == "observed\n"


def test_should_reject_inventory_when_distribution_is_duplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two installed records that normalize to the same package name
    serialized = json.dumps(
        [
            {"name": "Example-Package", "version": "1"},
            {"name": "example_package", "version": "1"},
        ]
    )
    monkeypatch.setattr(quality_bootstrap, "_probe", lambda *_args: serialized)
    # When: the duplicated installed inventory is verified
    with pytest.raises(RuntimeError, match="duplicate installed distribution"):
        # Then: inventory verification reports the normalized duplicate
        quality_bootstrap._verify_inventory(tmp_path / "python", tmp_path, {"example-package": "1"})


def test_should_refuse_bootstrap_when_virtual_environment_is_inside_the_work_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an older environment installed inside the work folder at the locator path
    requirements = tmp_path / "requirements"
    requirements.mkdir()
    (requirements / "quality.lock.txt").write_text("fixture", encoding="utf-8")
    (tmp_path / ".venv/bin").mkdir(parents=True)
    shared = use_fixture_shared_root(monkeypatch, tmp_path)
    # When: offline bootstrap checks the locator before installing anything
    with pytest.raises(RuntimeError, match="install inside the work folder"):
        quality_bootstrap.bootstrap(tmp_path)
    # Then: bootstrap refuses, keeps the old folder and creates nothing in the shared place
    assert (tmp_path / ".venv/bin").is_dir()
    assert not shared.exists()


def _recorded_bootstrap(
    root: Path, monkeypatch: pytest.MonkeyPatch, commands: list[tuple[str, ...]]
) -> None:
    requirements = root / "requirements"
    requirements.mkdir(exist_ok=True)
    (requirements / "quality.lock.txt").write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(quality_bootstrap, "locked_versions", lambda _path: {})
    monkeypatch.setattr(quality_bootstrap, "_verify_runtime", lambda *_args: None)
    monkeypatch.setattr(quality_bootstrap, "_verify_inventory", lambda *_args: None)
    monkeypatch.setattr(quality_bootstrap, "_run", lambda command, _root: commands.append(command))


def test_should_install_torch_from_exact_direct_url_when_bootstrap_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a fixture shared place and recorded bootstrap operations
    shared = use_fixture_shared_root(monkeypatch, tmp_path)
    commands: list[tuple[str, ...]] = []
    _recorded_bootstrap(tmp_path, monkeypatch, commands)

    # When: offline bootstrap assembles its installation command
    quality_bootstrap.bootstrap(tmp_path)

    # Then: the environment is created once in the shared place, with Torch from the exact URL
    folder = (tmp_path / ".venv").readlink()
    assert folder.parent == shared / "python-quality"
    assert commands[0][1:] == ("-m", "venv", str(folder))
    install = commands[1]
    assert install[0] == str(folder / "bin/python") and "--extra-index-url" not in install
    assert install[-1] == (
        "https://download-r2.pytorch.org/whl/cpu/"
        "torch-2.15.0%2Bcpu-cp314-cp314-manylinux_2_28_x86_64.whl"
        "#sha256=f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723"
    )
    # ... and the shared tools follow: the duplication tools, then the documentation tools.
    python = tmp_path / ".venv/bin/python"
    tools = tmp_path / "tools/quality/src/kamerton_quality"
    assert commands[-2:] == [
        (
            str(python),
            str(tools / "duplication_rules/duplication_tools.py"),
            "--repository-root",
            str(tmp_path),
        ),
        (str(python), str(tools / "docs_site/node_tools.py"), "--repository-root", str(tmp_path)),
    ]


def test_should_reuse_the_shared_environment_when_bootstrap_runs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one completed bootstrap of this work folder's quality environment
    use_fixture_shared_root(monkeypatch, tmp_path)
    commands: list[tuple[str, ...]] = []
    _recorded_bootstrap(tmp_path, monkeypatch, commands)
    quality_bootstrap.bootstrap(tmp_path)
    first = (tmp_path / ".venv").readlink()
    commands.clear()

    # When: bootstrap runs again with unchanged locks
    quality_bootstrap.bootstrap(tmp_path)

    # Then: nothing is created or installed; the complete environment is only verified
    assert (tmp_path / ".venv").readlink() == first
    assert not any("venv" in command or "install" in command for command in commands)
    assert commands[0] == (str(first / "bin/python"), "-m", "pip", "check")


def test_should_return_success_when_bootstrap_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a bootstrap entry point backed by a successful recorder
    observed: list[Path] = []

    def record_root(root: Path) -> None:
        observed.append(root)

    monkeypatch.setattr(quality_bootstrap, "bootstrap", record_root)
    # When: the command-line entry point runs for the repository root
    exit_code = quality_bootstrap.main(["--repository-root", str(tmp_path)])
    # Then: bootstrap returns success after receiving the requested root
    assert exit_code == 0
    assert observed == [tmp_path]
