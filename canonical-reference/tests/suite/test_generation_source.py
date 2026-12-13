"""Focused exact-commit provenance tests for generated artifact inputs."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.coverage_execution.coverage_environment_hosts import staged_test_executable
from kamerton_quality.gate_registry import RegistryError

from kamerton_canonical.runner.suite.generation_source import (
    GenerationSourceError,
    committed_generation_source,
    generation_source_payloads,
    generation_source_record,
    require_public_generation_source,
    validate_generation_source_paths,
)

_SOURCE_PATHS = ("inputs/decision.json", "inputs/generator.py")
_TEST_TOOL_RECEIPT = "build/coverage/tmp/test-tools.json"
_TEST_TOOL_SCHEMA = "kamerton.coverage-test-tools/v1"


def _resolved_git_executable(repository_root: Path) -> str:
    candidate = shutil.which("git")
    if candidate is None:
        candidate = staged_test_executable(repository_root, "git").as_posix()
    executable = Path(candidate).resolve(strict=True)
    assert executable.is_absolute() and executable.is_file()
    assert os.access(executable, os.X_OK)
    return executable.as_posix()


@pytest.fixture(scope="module")
def git_executable() -> str:
    return _resolved_git_executable(Path(__file__).resolve().parents[3])


def _git(git_executable: str, root: Path, *arguments: str) -> str:
    result = subprocess.run(
        [git_executable, "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    return result.stdout.strip()


def _repository(root: Path, git_executable: str) -> tuple[Path, str]:
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "decision.json").write_bytes(b'{"decision_id":"TEST-001"}')
    (inputs / "generator.py").write_bytes(b"VALUE = 1\n")
    _git(git_executable, root, "init", "--quiet")
    _git(git_executable, root, "add", "--", *_SOURCE_PATHS)
    _git(
        git_executable,
        root,
        "-c",
        "user.name=Kamerton Tests",
        "-c",
        "user.email=tests@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )
    return root, _git(git_executable, root, "rev-parse", "--verify", "HEAD^{commit}")


def _committed_lifecycle_source(root: Path) -> tuple[Path, str]:
    """Commit real lifecycle inputs and an actual trusted host locator in one tiny checkout."""
    for relative, payload in {
        "pylock.toml": b"# authored dependency lock fixture\n",
        "canonical-reference/witnesses/fixture.py": b"VALUE = 1\n",
    }.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    git = _resolved_git_executable(Path(__file__).resolve().parents[3])
    locator = root / _TEST_TOOL_RECEIPT
    locator.parent.mkdir(parents=True)
    locator.write_text(
        json.dumps({"schema": _TEST_TOOL_SCHEMA, "git_executable": git}), encoding="utf-8"
    )
    _git(git, root, "init", "--quiet")
    _git(git, root, "add", ".")
    _git(
        git,
        root,
        "-c",
        "user.name=Source Capture Tests",
        "-c",
        "user.email=tests@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )
    return root, git


def _write_test_tools(root: Path, tool_names: tuple[str, ...]) -> Path:
    tools = {"schema": _TEST_TOOL_SCHEMA}
    for tool_name in tool_names:
        host = root / f"runner-bin/{tool_name}"
        host.parent.mkdir(exist_ok=True)
        host.write_bytes(f"{tool_name} host".encode())
        host.chmod(0o700)
        tools[f"{tool_name}_executable"] = host.resolve().as_posix()
    receipt = root / _TEST_TOOL_RECEIPT
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(tools), encoding="utf-8")
    return receipt


@pytest.mark.parametrize(
    "tool_names",
    (
        pytest.param(("git",), id="git-only"),
        pytest.param(("git", "julia"), id="git-and-julia"),
    ),
)
def test_should_resolve_runner_git_when_measured_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_names: tuple[str, ...]
) -> None:
    # Given: either supported runner receipt and no Git on the measured PATH
    _write_test_tools(tmp_path, tool_names)
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    # When: the generation-source fixture resolves its Git dependency
    observed = _resolved_git_executable(tmp_path)

    # Then: it uses the supplied absolute host without opening the measured PATH
    assert observed == (tmp_path / "runner-bin/git").resolve().as_posix()


def test_should_refuse_unexpected_runner_tool_fields_when_measured_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: otherwise valid staged tools with an unregistered locator field
    receipt = _write_test_tools(tmp_path, ("git", "julia"))
    tools = json.loads(receipt.read_bytes())
    tools["unexpected_executable"] = tools["git_executable"]
    receipt.write_text(json.dumps(tools), encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    # When: the generation-source fixture reads the closed locator
    # Then: the existing strict reader refuses the unknown field
    with pytest.raises(RegistryError, match="staged test tools locator schema differs"):
        _resolved_git_executable(tmp_path)


class WhenCommittedGenerationSourceIsCaptured:
    def should_measure_head_and_allow_unrelated_generated_outputs(
        self, tmp_path: Path, git_executable: str
    ) -> None:
        # Given: two committed inputs plus an unrelated untracked CAS output
        root, revision = _repository(tmp_path / "repository", git_executable)
        output = root / "objects" / "sha256" / "aa" / "payload"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"generated-output")

        # When: provenance is captured with derived and matching supplied revisions
        derived = committed_generation_source(
            source_root=root,
            supplied_revision=None,
            source_paths=_SOURCE_PATHS,
            git_executable=git_executable,
        )
        supplied = committed_generation_source(
            source_root=root,
            supplied_revision=revision,
            source_paths=_SOURCE_PATHS,
            git_executable=git_executable,
        )

        # Then: both snapshots bind HEAD and exactly the declared bytes, not the output
        assert derived == supplied
        assert derived.reference_revision == revision
        assert tuple(name for name, _payload in derived.payloads) == _SOURCE_PATHS
        assert output.relative_to(root).as_posix() not in dict(derived.payloads)

    def should_refuse_malformed_or_mismatched_revision_claims(
        self, tmp_path: Path, git_executable: str
    ) -> None:
        # Given: one clean committed source tree
        root, _revision = _repository(tmp_path / "repository", git_executable)

        # When: malformed and well-formed-but-foreign assertions are authenticated
        # Then: both revision assertions fail closed
        with pytest.raises(GenerationSourceError, match="lowercase 40-hex"):
            committed_generation_source(
                source_root=root,
                supplied_revision="not-a-revision",
                source_paths=_SOURCE_PATHS,
                git_executable=git_executable,
            )
        with pytest.raises(GenerationSourceError, match="does not match"):
            committed_generation_source(
                source_root=root,
                supplied_revision="0" * 40,
                source_paths=_SOURCE_PATHS,
                git_executable=git_executable,
            )

    def should_compare_raw_bytes_even_when_git_hides_worktree_drift(
        self, tmp_path: Path, git_executable: str
    ) -> None:
        # Given: Git has been told to omit one tracked input from ordinary status checks
        root, revision = _repository(tmp_path / "repository", git_executable)
        hidden = root / "inputs" / "generator.py"
        _git(
            git_executable,
            root,
            "update-index",
            "--assume-unchanged",
            "inputs/generator.py",
        )
        hidden.write_bytes(b"VALUE = 2\n")
        assert _git(git_executable, root, "status", "--short") == ""

        # When: raw working bytes are compared with the committed blob
        # Then: assume-unchanged cannot launder the mutation into a generation receipt
        with pytest.raises(GenerationSourceError, match="differs from the reference revision"):
            committed_generation_source(
                source_root=root,
                supplied_revision=revision,
                source_paths=_SOURCE_PATHS,
                git_executable=git_executable,
            )

    def should_ignore_git_replacement_objects_when_resolving_commit_bytes(
        self, tmp_path: Path, git_executable: str
    ) -> None:
        # Given: HEAD names commit A while a replace ref redirects ordinary reads to commit B
        root, original = _repository(tmp_path / "repository", git_executable)
        replacement_source = root / "inputs" / "generator.py"
        replacement_source.write_bytes(b"VALUE = 2\n")
        _git(git_executable, root, "add", "--", "inputs/generator.py")
        _git(
            git_executable,
            root,
            "-c",
            "user.name=Kamerton Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "replacement",
        )
        replacement = _git(git_executable, root, "rev-parse", "--verify", "HEAD^{commit}")
        _git(git_executable, root, "replace", original, replacement)
        _git(git_executable, root, "update-ref", "HEAD", original)

        # When: source bytes match only the replacement commit
        # Then: replacement refs cannot certify those bytes under commit A's identity
        with pytest.raises(GenerationSourceError, match="differs from the reference revision"):
            committed_generation_source(
                source_root=root,
                supplied_revision=original,
                source_paths=_SOURCE_PATHS,
                git_executable=git_executable,
            )

    def should_ignore_inherited_git_repository_selectors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_executable: str
    ) -> None:
        # Given: checkout A is the requested source while Git variables point at checkout B
        requested, requested_revision = _repository(tmp_path / "requested", git_executable)
        redirected, _initial_redirected_revision = _repository(
            tmp_path / "redirected", git_executable
        )
        (redirected / "inputs" / "generator.py").write_bytes(b"VALUE = 2\n")
        _git(git_executable, redirected, "add", "--", "inputs/generator.py")
        _git(
            git_executable,
            redirected,
            "-c",
            "user.name=Kamerton Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "redirected",
        )
        redirected_revision = _git(
            git_executable, redirected, "rev-parse", "--verify", "HEAD^{commit}"
        )
        assert requested_revision != redirected_revision
        monkeypatch.setenv("GIT_DIR", str(redirected / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(redirected))
        monkeypatch.setenv("GIT_COMMON_DIR", str(redirected / ".git"))

        # When: provenance is measured for checkout A
        captured = committed_generation_source(
            source_root=requested,
            supplied_revision=requested_revision,
            source_paths=_SOURCE_PATHS,
            git_executable=git_executable,
        )

        # Then: inherited selectors cannot substitute checkout B's identity or objects
        assert captured.reference_revision == requested_revision

    @pytest.mark.parametrize("malformed", [(7,), ([],)], ids=("malformed0", "malformed1"))
    def should_translate_non_string_source_paths_to_a_domain_error(
        self, tmp_path: Path, malformed: object, git_executable: str
    ) -> None:
        # Given: a valid repository and a malformed runtime closure value
        root, revision = _repository(tmp_path / "repository", git_executable)

        # When: malformed elements reach the provenance boundary
        # Then: they fail there rather than in sorting
        with pytest.raises(GenerationSourceError, match="tuple of strings"):
            committed_generation_source(
                source_root=root,
                supplied_revision=revision,
                source_paths=cast(Any, malformed),
                git_executable=git_executable,
            )

    def should_refuse_absent_declared_inputs_and_nonrepositories(
        self, tmp_path: Path, git_executable: str
    ) -> None:
        # Given: a clean repository plus an untracked file falsely declared as committed
        root, revision = _repository(tmp_path / "repository", git_executable)
        untracked = root / "inputs" / "untracked.py"
        untracked.write_bytes(b"VALUE = 3\n")

        # When: absent commit blobs and roots without Git identity are inspected
        # Then: both invalid provenance claims fail closed
        with pytest.raises(GenerationSourceError, match="absent from the reference revision"):
            committed_generation_source(
                source_root=root,
                supplied_revision=revision,
                source_paths=(*_SOURCE_PATHS, "inputs/untracked.py"),
                git_executable=git_executable,
            )
        with pytest.raises(GenerationSourceError, match="cannot resolve"):
            committed_generation_source(
                source_root=tmp_path / "not-a-repository",
                supplied_revision=None,
                source_paths=_SOURCE_PATHS,
                git_executable=git_executable,
            )


@pytest.mark.parametrize(
    ("paths", "pattern"),
    (
        pytest.param((), "nonempty, sorted, and unique", id="empty"),
        pytest.param(("inputs/z.py", "inputs/a.py"), "nonempty, sorted, and unique", id="unsorted"),
        pytest.param(("/abs/path.py",), "canonical and relative", id="absolute"),
        pytest.param(("../escape.py",), "canonical and relative", id="parent-escape"),
    ),
)
def test_should_refuse_noncanonical_source_closures_when_paths_are_validated(
    paths: tuple[str, ...], pattern: str
) -> None:
    # Given: a source closure that is empty, unsorted, absolute, or escapes its root.
    # When: generation source paths are validated.
    with pytest.raises(GenerationSourceError, match=pattern):
        # Then: malformed closures fail before any file or Git lookup executes.
        validate_generation_source_paths(paths)


def test_should_refuse_symlink_and_nonroot_or_foreign_public_source_when_provenance_runs(
    tmp_path: Path, git_executable: str
) -> None:
    # Given: a committed repository containing a symlinked input and a nested subdirectory.
    root, revision = _repository(tmp_path / "repository", git_executable)
    for locator_root in (root, root / "inputs"):
        locator = locator_root / _TEST_TOOL_RECEIPT
        locator.parent.mkdir(parents=True, exist_ok=True)
        locator.write_text(
            json.dumps({"schema": _TEST_TOOL_SCHEMA, "git_executable": git_executable}),
            encoding="utf-8",
        )
    target = tmp_path / "outside.py"
    target.write_bytes(b"VALUE = 9\n")
    (root / "inputs/link.py").symlink_to(target)
    # When: symlinked inputs, a subdirectory root, and an invalid public commit are checked.
    # Then: each provenance violation raises GenerationSourceError without fallback.
    with pytest.raises(GenerationSourceError, match="regular non-symlink"):
        generation_source_payloads(root, ("inputs/link.py",))
    with pytest.raises(GenerationSourceError, match="Git worktree root"):
        generation_source_record(root / "inputs")
    with pytest.raises(GenerationSourceError):
        require_public_generation_source(root, "not-a-commit", "0" * 40, _SOURCE_PATHS)
    require_public_generation_source(root, None, "0" * 40, _SOURCE_PATHS)
    assert revision == _git(git_executable, root, "rev-parse", "--verify", "HEAD^{commit}")
