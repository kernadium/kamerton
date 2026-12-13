"""Direct controls for the shared read-only Git runner: closed env, safe.directory, timeout."""

from __future__ import annotations

import dataclasses
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from benchmark_support import run_git
from fixture_git_support import fixture_git_executable, stage_fixture_git
from kamerton_benchmark.runtime import git_runner
from kamerton_benchmark.runtime.git_runner import (
    BenchmarkSourceError,
    GitRunner,
    open_git_runner,
)


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(stat.S_IRWXU)
    return path.resolve(strict=True)


def test_should_isolate_git_environment_and_bind_safe_directory_when_runner_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a checkout worktree, caller GIT_* variables, and an executable probe script.
    worktree = (tmp_path / "repo").resolve()
    worktree.mkdir()
    probe = _write_executable(
        tmp_path / "git-probe",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "payload = {\n"
        "    'argv': sys.argv[1:],\n"
        "    'git_env': {k: v for k, v in os.environ.items() if k.startswith('GIT_')},\n"
        "}\n"
        "print(json.dumps(payload))\n",
    )
    monkeypatch.setenv("GIT_DIR", "/attacker/git-dir")
    monkeypatch.setenv("GIT_WORK_TREE", "/attacker/work-tree")
    monkeypatch.setenv("GIT_REPLACE_REF_BASE", "refs/attacker/")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.sshCommand=false'")
    runner = GitRunner(worktree, probe)
    # When: execute_result runs a read-only Git query.
    completed = runner.execute_result("rev-parse", "HEAD")
    observed = json.loads(completed.stdout.decode("utf-8"))
    # Then: caller GIT_* vars are stripped, closed config is set, and safe.directory binds root.
    assert completed.returncode == 0
    assert observed["argv"] == [
        "--no-optional-locks",
        "--no-replace-objects",
        "-C",
        str(worktree),
        "rev-parse",
        "HEAD",
    ]
    assert observed["git_env"] == {
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_KEY_0": "safe.directory",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_VALUE_0": str(worktree),
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }


def test_should_fail_closed_with_timeout_cause_when_git_subprocess_hangs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a worktree, a hanging probe executable, and a bounded module timeout.
    worktree = (tmp_path / "repo").resolve()
    worktree.mkdir()
    sleeper = _write_executable(
        tmp_path / "git-sleep",
        f"#!{sys.executable}\nimport time\ntime.sleep(5)\n",
    )
    monkeypatch.setattr(git_runner, "_GIT_COMMAND_TIMEOUT_SECONDS", 0.05)
    runner = GitRunner(worktree, sleeper)
    # When: execute runs the hanging command.
    # Then: GitRunner exposes no timeout hook and raises BenchmarkSourceError with TimeoutExpired.
    assert [field.name for field in dataclasses.fields(GitRunner)] == ["worktree", "executable"]
    with pytest.raises(BenchmarkSourceError, match="failed to execute") as caught:
        runner.execute("rev-parse", "HEAD")
    assert isinstance(caught.value.__cause__, subprocess.TimeoutExpired)


def test_should_preserve_git_stderr_when_git_query_exits_nonzero(tmp_path: Path) -> None:
    # Given: a worktree and a probe executable that writes an error to stderr and exits 128.
    worktree = (tmp_path / "repo").resolve()
    worktree.mkdir()
    failing = _write_executable(
        tmp_path / "git-fail",
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('fatal: dubious ownership in repository\\n')\n"
        "raise SystemExit(128)\n",
    )
    runner = GitRunner(worktree, failing)
    # When: execute invokes the failing command.
    # Then: BenchmarkSourceError preserves the decoded stderr diagnostic.
    with pytest.raises(
        BenchmarkSourceError,
        match=r"Git source query exited non-zero: fatal: dubious ownership in repository",
    ):
        runner.execute("rev-parse", "--show-toplevel")


def test_should_require_existing_worktree_root_when_opening_git_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a missing folder, a real Git repository root, and a nested subdirectory inside it.
    repo = tmp_path / "worktree"
    repo.mkdir()
    run_git(repo, "init", "--object-format=sha1", "-q")
    stage_fixture_git(repo)
    nested = repo / "sub"
    nested.mkdir()
    # When: open_git_runner opens the missing path, nested subdirectory, and repository root.
    # Then: missing and nested paths fail closed while the top-level worktree succeeds,
    # including under a stripped PATH using the staged locator from tool_root.
    with pytest.raises(BenchmarkSourceError, match="source directory does not exist"):
        open_git_runner(tmp_path / "missing")
    with pytest.raises(BenchmarkSourceError, match="not the Git worktree root"):
        open_git_runner(nested, tool_root=repo)
    opened = open_git_runner(repo)
    assert opened.worktree == repo.resolve(strict=True)
    assert opened.execute("rev-parse", "--is-inside-work-tree").strip() == b"true"
    safe_dir = opened.execute("config", "--show-scope", "--get-all", "safe.directory").decode()
    assert safe_dir.strip() == f"command\t{opened.worktree}"
    monkeypatch.setenv("PATH", "")
    with pytest.raises(BenchmarkSourceError, match="not the Git worktree root"):
        open_git_runner(nested, tool_root=repo)
    assert open_git_runner(repo).worktree == repo.resolve(strict=True)


def _write_staged_git_locator(root: Path, executable: Path) -> Path:
    locator = root / "build/coverage/tmp/test-tools.json"
    locator.parent.mkdir(parents=True, exist_ok=True)
    locator.write_text(
        json.dumps(
            {
                "git_executable": executable.as_posix(),
                "schema": "kamerton.coverage-test-tools/v1",
            }
        ),
        encoding="utf-8",
    )
    return locator


def test_should_open_clone_and_linked_worktree_via_locator_when_path_is_stripped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a regular clone (.git directory), a linked worktree (.git file), and an empty PATH.
    git_bin = fixture_git_executable()
    checkout_with_locator = tmp_path / "checkout-with-locator"
    _write_staged_git_locator(checkout_with_locator, git_bin)
    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    run_git(main_repo, "init", "--object-format=sha1", "-q")
    (main_repo / "VERSION").write_text("1.0.0\n", encoding="ascii")
    run_git(main_repo, "add", "VERSION")
    run_git(
        main_repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "init",
    )
    linked = tmp_path / "linked-worktree"
    run_git(main_repo, "worktree", "add", "--detach", str(linked), "HEAD")
    assert (main_repo / ".git").is_dir() and (linked / ".git").is_file()
    monkeypatch.setenv("PATH", "")
    # When: open_git_runner opens both the clone and linked worktree via explicit tool_root.
    main_runner = open_git_runner(main_repo, tool_root=checkout_with_locator)
    linked_runner = open_git_runner(linked, tool_root=checkout_with_locator)
    # Then: both resolve HEAD cleanly from the explicit tool_root locator, while omitting tool_root
    # fails closed without falling back to the harness checkout.
    main_head = main_runner.execute("rev-parse", "HEAD").decode("ascii").strip()
    linked_head = linked_runner.execute("rev-parse", "HEAD").decode("ascii").strip()
    assert main_head == linked_head
    assert git_runner.SHA1_OBJECT_ID_PATTERN.fullmatch(main_head) is not None
    assert linked_runner.worktree == linked.resolve(strict=True)
    with pytest.raises(BenchmarkSourceError, match="no staged locator exists"):
        open_git_runner(main_repo)


@pytest.mark.parametrize(
    ("defect", "expected_pattern"),
    [
        pytest.param("corrupt-local", "cannot be parsed", id="corrupt-local-locator"),
        pytest.param("symlink-local", "no staged locator exists", id="symlink-local-locator"),
        pytest.param("symlink-target", "absolute resolved binary", id="symlink-git-binary"),
        pytest.param("absent-local", "no staged locator exists", id="absent-local-locator"),
    ],
)
def test_should_fail_closed_when_stripped_path_locator_is_defective_or_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    defect: str,
    expected_pattern: str,
) -> None:
    # Given: a real Git repo, an empty PATH, and one planted locator defect.
    git_bin = fixture_git_executable()
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init", "--object-format=sha1", "-q")
    local = repo / "build/coverage/tmp/test-tools.json"
    if defect == "corrupt-local":
        local.parent.mkdir(parents=True)
        local.write_text("{corrupt", encoding="utf-8")
    elif defect == "symlink-local":
        external = tmp_path / "external"
        external.mkdir()
        _write_staged_git_locator(external, git_bin)
        local.parent.mkdir(parents=True)
        local.symlink_to(external / "build/coverage/tmp/test-tools.json")
    elif defect == "symlink-target":
        alias = tmp_path / "git-alias"
        alias.symlink_to(git_bin)
        _write_staged_git_locator(repo, alias)
    monkeypatch.setenv("PATH", "")
    # When: open_git_runner tries to locate git under the closed PATH.
    # Then: every defective or absent locator fails closed without silently falling back.
    with pytest.raises(BenchmarkSourceError, match=expected_pattern):
        open_git_runner(repo)
