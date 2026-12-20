"""Setup's test tool locator: the one file closed test children read to find git and Julia."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from kamerton_build import process_environment, shared_tools
from kamerton_quality import cli, rust_tests
from kamerton_quality.cli import main
from kamerton_quality.coverage_execution import coverage_environment, coverage_environment_hosts
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.gate_registry import RegistryError
from kamerton_smoke import process

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable


def test_should_write_the_locator_its_readers_accept_when_test_tools_are_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a work folder without the locator and a PATH that holds git
    git = fixture_executable("git")
    monkeypatch.setenv("PATH", str(git.parent))
    with pytest.raises(process.StagedExecutableError):
        process.staged_executable(tmp_path, "git")
    # When: the test tools are staged, as setup does
    status = main(["stage-test-tools", "--repository-root", str(tmp_path)])
    # Then: the locator exists, its reader accepts it, and it names the resolved git
    assert status == 0
    assert process.staged_executable(tmp_path, "git") == git


@pytest.mark.parametrize(
    ("options", "expected"),
    [([], False), (["--include-rust"], True)],
    ids=["without-rust", "with-rust"],
)
def test_should_pass_the_rust_option_when_test_tools_are_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], expected: bool
) -> None:
    # Given: a staging function that records its call
    calls: list[bool] = []
    monkeypatch.setattr(
        coverage_environment,
        "stage_test_git_executable",
        lambda _root, _environment, *, include_rust: calls.append(include_rust),
    )
    # When: the staging command runs with or without the Rust option
    status = cli.main(["stage-test-tools", "--repository-root", str(tmp_path), *options])
    # Then: the Rust hosts are staged only when asked for
    assert status == 0
    assert calls == [expected]


def test_should_keep_the_rust_locator_when_a_later_setup_stages_without_rust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a locator with a valid Rust object, as the Rust setup left it
    git = fixture_executable("git")
    monkeypatch.setenv("PATH", str(git.parent))
    rust = {"channel": "fixture", "cargo_home": "/fixture/cargo"}
    monkeypatch.setattr(coverage_environment_hosts, "validate_rust_fixture_tools", dict)
    locator = tmp_path / "build/coverage/tmp/test-tools.json"
    locator.parent.mkdir(parents=True)
    locator.write_text(json.dumps({"git_executable": "/old/git", "rust": rust}))
    # When: another family's setup stages the tools without the Rust option
    coverage_environment.stage_test_git_executable(tmp_path, {"PATH": str(git.parent)})
    # Then: the git host is refreshed and the Rust object is still there
    staged = json.loads(locator.read_text())
    assert staged["git_executable"] == git.as_posix()
    assert staged["rust"] == rust


class _ActivationSeenError(Exception):
    """Raised by the stub to stop staging once the caller environment is captured."""


def test_should_not_pass_the_setup_pin_when_rust_fixture_hosts_are_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the environment setup gives every command it starts, and a stub that records it
    root = Path(__file__).resolve().parents[4]
    cargo_home = (tmp_path / "cargo").resolve()
    rustup_home = (tmp_path / "rustup").resolve()
    cargo_home.mkdir()
    rustup_home.mkdir()
    setup_environment = {
        **process_environment.environment({}, setup=True),
        "CARGO_HOME": cargo_home.as_posix(),
        "RUSTUP_HOME": rustup_home.as_posix(),
    }
    seen: list[dict[str, str]] = []

    def stop(_root: Path, runner: dict[str, str], *_homes: Path, **_options: object) -> object:
        seen.append(dict(runner))
        raise _ActivationSeenError

    monkeypatch.setattr(coverage_rust_environment, "activate_standalone_cpu_rust_environment", stop)
    # When: the Rust fixture hosts are staged from that environment
    with pytest.raises(_ActivationSeenError):
        coverage_environment_hosts._rust_fixture_tools(root, setup_environment, None)
    # Then: the setup pin that the semantic-override check rejects never reaches it
    assert "RUSTUP_AUTO_INSTALL" in setup_environment
    assert "RUSTUP_AUTO_INSTALL" not in seen[0]


def _write_fake_staged_locator(root: Path, *, include_rust: bool = False) -> dict[str, str]:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    tools: dict[str, object] = {"schema": "kamerton.coverage-test-tools/v1"}
    exe_paths: dict[str, str] = {}
    names = ("git",) if not include_rust else ("git", "cargo", "rustc", "rustup", "cc", "ld")
    for name in names:
        exe = bin_dir / name
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)
        exe_paths[name] = exe.resolve().as_posix()
    tools["git_executable"] = exe_paths["git"]
    if include_rust:
        cargo_home = (root / "cargo-home").resolve()
        rustup_home = (root / "rustup-home").resolve()
        cargo_home.mkdir(parents=True, exist_ok=True)
        rustup_home.mkdir(parents=True, exist_ok=True)
        tools["rust"] = {
            "channel": "1.94.1",
            "cargo_executable": exe_paths["cargo"],
            "rustc_executable": exe_paths["rustc"],
            "rustup_executable": exe_paths["rustup"],
            "native_linker_executable": exe_paths["cc"],
            "native_ld_executable": exe_paths["ld"],
            "c_compiler_executable": exe_paths["cc"],
            "cargo_home": cargo_home.as_posix(),
            "rustup_home": rustup_home.as_posix(),
        }
        exe_paths["cargo_home"] = cargo_home.as_posix()
        exe_paths["rustup_home"] = rustup_home.as_posix()
    locator = root / "build/coverage/tmp/test-tools.json"
    locator.parent.mkdir(parents=True, exist_ok=True)
    locator.write_text(json.dumps(tools), encoding="utf-8")
    return exe_paths


def test_should_fall_back_to_checkout_locator_when_path_is_closed_and_root_lacks_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a closed PATH, an unstaged work root, and a checkout holding valid staged tools.
    work_root = tmp_path / "work"
    work_root.mkdir()
    checkout = tmp_path / "checkout"
    staged = _write_fake_staged_locator(checkout, include_rust=True)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", checkout)
    # When: git_executable and rust_tests._cargo_command resolve hosts under the closed PATH.
    git = shared_tools.git_executable(work_root)
    argv, env = rust_tests._cargo_command(work_root, ("cargo", "+1.94.1"))
    # Then: both resolve from the checkout's staged locator with matching Rust environment.
    assert git == staged["git"]
    assert argv == [staged["cargo"]]
    assert env is not None
    assert env["CARGO_HOME"] == staged["cargo_home"]
    assert env["RUSTUP_HOME"] == staged["rustup_home"]
    assert env["RUSTC"] == staged["rustc"]


@pytest.mark.parametrize(
    "defect",
    [pytest.param("corrupt-json", id="corrupt-json"), pytest.param("symlink", id="symlink")],
)
def test_should_refuse_corrupt_root_locator_when_checkout_locator_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: a closed PATH, a valid checkout locator, and a corrupt/symlinked locator under root.
    work_root = tmp_path / "work"
    checkout = tmp_path / "checkout"
    _write_fake_staged_locator(checkout, include_rust=True)
    locator = work_root / "build/coverage/tmp/test-tools.json"
    locator.parent.mkdir(parents=True, exist_ok=True)
    if defect == "corrupt-json":
        locator.write_text("{corrupt", encoding="utf-8")
    else:
        locator.symlink_to(checkout / "build/coverage/tmp/test-tools.json")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", checkout)
    # When: git and cargo resolution run under the closed PATH.
    # Then: root's defective locator raises RegistryError instead of silently using checkout.
    with pytest.raises(RegistryError):
        shared_tools.git_executable(work_root)
    with pytest.raises(RegistryError):
        rust_tests._cargo_command(work_root, ("cargo", "+1.94.1"))


def test_should_raise_registry_error_when_closed_path_has_no_staged_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a closed PATH where neither the work root nor checkout has test-tools.json.
    work_root = tmp_path / "work"
    checkout = tmp_path / "checkout"
    work_root.mkdir()
    checkout.mkdir()
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", checkout)
    # When: git and cargo resolution run without PATH or any locator.
    # Then: both raise RegistryError naming the missing locator rather than returning bare names.
    with pytest.raises(RegistryError, match="staged test-tools locator is missing"):
        shared_tools.git_executable(work_root)
    with pytest.raises(RegistryError, match="staged test-tools locator is missing"):
        rust_tests._cargo_command(work_root, ("cargo",))


def test_should_raise_registry_error_when_closed_path_cargo_channel_mismatches_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a closed PATH and a staged Rust locator pinned to 1.94.1, not nightly.
    checkout = tmp_path / "checkout"
    _write_fake_staged_locator(checkout, include_rust=True)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", checkout)
    # When: _cargo_command is asked to run cargo +nightly.
    # Then: RegistryError names both the staged channel and the requested mismatch.
    with pytest.raises(RegistryError, match=r"1\.94\.1.*\+nightly"):
        rust_tests._cargo_command(checkout, ("cargo", "+nightly"))


def _fake_rust_tools(root: Path) -> tuple[Path, dict[str, str]]:
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_paths: dict[str, str] = {}
    for name in ("git", "cargo", "rustc", "rustup", "cc", "ld"):
        exe = bin_dir / name
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)
        exe_paths[name] = exe.resolve().as_posix()
    cargo_home = (root / "cargo-home").resolve()
    rustup_home = (root / "rustup-home").resolve()
    cargo_home.mkdir(parents=True, exist_ok=True)
    rustup_home.mkdir(parents=True, exist_ok=True)
    rust = {
        "channel": "1.94.1",
        "cargo_executable": exe_paths["cargo"],
        "rustc_executable": exe_paths["rustc"],
        "rustup_executable": exe_paths["rustup"],
        "native_linker_executable": exe_paths["cc"],
        "native_ld_executable": exe_paths["ld"],
        "c_compiler_executable": exe_paths["cc"],
        "cargo_home": cargo_home.as_posix(),
        "rustup_home": rustup_home.as_posix(),
    }
    return bin_dir, rust


def test_should_preserve_rust_locator_when_non_rust_and_rust_staging_interleave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a fresh root with no locator yet and a paused non-Rust staging call inside its lock.
    bin_dir, rust_tools = _fake_rust_tools(tmp_path)
    runner = {"PATH": bin_dir.as_posix()}
    monkeypatch.setattr(
        coverage_environment_hosts, "_rust_fixture_tools", lambda *_args: dict(rust_tools)
    )
    original_kept = coverage_environment_hosts._kept_rust_fixture_tools
    non_rust_entered = threading.Event()
    release_non_rust = threading.Event()
    rust_finished = threading.Event()

    def paused_kept(receipt_path: Path) -> dict[str, str] | None:
        result = original_kept(receipt_path)
        assert result is None
        non_rust_entered.set()
        assert release_non_rust.wait(timeout=3.0)
        return result

    monkeypatch.setattr(coverage_environment_hosts, "_kept_rust_fixture_tools", paused_kept)

    def run_rust() -> None:
        coverage_environment.stage_test_git_executable(tmp_path, runner, include_rust=True)
        rust_finished.set()

    # When: Rust staging enters concurrently while non-Rust holds the stale empty read.
    with ThreadPoolExecutor(max_workers=2) as pool:
        non_rust_future = pool.submit(
            coverage_environment.stage_test_git_executable, tmp_path, runner
        )
        assert non_rust_entered.wait(timeout=3.0)
        rust_future = pool.submit(run_rust)
        assert not rust_finished.wait(timeout=0.05)
        # Cross-process check: another process cannot acquire LOCK_EX while the lock is held.
        probe = subprocess.run(
            (
                sys.executable,
                "-c",
                "import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY); "
                "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)",
                str(tmp_path / "build/coverage/tmp"),
            ),
            capture_output=True,
            check=False,
            timeout=10,
        )
        assert probe.returncode != 0
        release_non_rust.set()
        non_rust_future.result(timeout=5.0)
        rust_future.result(timeout=5.0)
    # Then: Rust waits for non-Rust's publish rather than losing its update, leaving no stray files.
    assert rust_finished.is_set()
    assert coverage_environment_hosts.selected_rust_tools(tmp_path) == rust_tools
    assert [path.name for path in (tmp_path / "build/coverage/tmp").iterdir()] == [
        "test-tools.json"
    ]


def test_should_merge_rust_locator_when_rust_publishes_before_non_rust_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a fresh root where a non-Rust caller pauses right before locking to publish.
    bin_dir, rust_tools = _fake_rust_tools(tmp_path)
    runner = {"PATH": bin_dir.as_posix()}
    monkeypatch.setattr(
        coverage_environment_hosts, "_rust_fixture_tools", lambda *_args: dict(rust_tools)
    )
    original_publish = coverage_environment_hosts._publish_test_tools_receipt
    before_lock = threading.Event()
    allow_publish = threading.Event()

    def intercepted_publish(receipt_path: Path, tools: dict[str, str | dict[str, str]]) -> None:
        if "rust" not in tools:
            before_lock.set()
            assert allow_publish.wait(timeout=3.0)
        original_publish(receipt_path, tools)

    monkeypatch.setattr(
        coverage_environment_hosts, "_publish_test_tools_receipt", intercepted_publish
    )
    # When: Rust stages to completion before the paused non-Rust caller acquires the receipt lock.
    with ThreadPoolExecutor(max_workers=1) as pool:
        non_rust_future = pool.submit(
            coverage_environment.stage_test_git_executable, tmp_path, runner
        )
        assert before_lock.wait(timeout=3.0)
        coverage_environment.stage_test_git_executable(tmp_path, runner, include_rust=True)
        allow_publish.set()
        non_rust_future.result(timeout=5.0)
    # Then: non-Rust reads the just-published Rust locator under lock and preserves it.
    assert coverage_environment_hosts.selected_rust_tools(tmp_path) == rust_tools


def test_should_default_unset_rust_homes_to_home_directories_when_staging_in_ordinary_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: HOME with real .cargo and .rustup folders and unset CARGO_HOME/RUSTUP_HOME.
    root = Path(__file__).resolve().parents[4]
    cargo = (tmp_path / ".cargo").resolve()
    rustup = (tmp_path / ".rustup").resolve()
    cargo.mkdir()
    rustup.mkdir()
    seen: list[tuple[dict[str, str], Path, Path]] = []

    def stop(
        _root: Path, runner: dict[str, str], cargo_home: Path, rustup_home: Path, **_options: object
    ) -> object:
        seen.append((dict(runner), cargo_home, rustup_home))
        raise _ActivationSeenError

    monkeypatch.setattr(coverage_rust_environment, "activate_standalone_cpu_rust_environment", stop)
    # When: ordinary setup stages Rust fixture tools with only HOME set.
    with pytest.raises(_ActivationSeenError):
        coverage_environment_hosts._rust_fixture_tools(root, {"HOME": str(tmp_path)}, None)
    # Then: rustup defaults $HOME/.cargo and $HOME/.rustup pass, and empty explicit fails.
    assert seen[0][1:] == (cargo, rustup)
    assert seen[0][0]["CARGO_HOME"] == cargo.as_posix()
    assert seen[0][0]["RUSTUP_HOME"] == rustup.as_posix()
    with pytest.raises(RegistryError, match="CARGO_HOME is set to an empty path"):
        coverage_environment_hosts._rust_fixture_tools(
            root, {"HOME": str(tmp_path), "CARGO_HOME": ""}, None
        )
