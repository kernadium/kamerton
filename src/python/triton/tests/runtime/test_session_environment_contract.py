"""Given/When/Then contract: the environment every python_triton test session starts from.

The session hook (tests/conftest.py) prepares the process environment before collection. A warm
cache hides compile-time warnings that -W error turns into failures only when a kernel
compiles, so a given non-empty cache stops the session, and an absent one becomes a private
empty cache the session removes when it ends. In the closed coverage environment (empty PATH)
git comes only from the coverage runner's test-tools receipt, as a private git-only PATH entry.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from tests.runtime.session_environment_test_support import (
    TEST_TOOLS_RECEIPT,
    TEST_TOOLS_SCHEMA,
    TRITON_CACHE_VARIABLE,
    TUNING_STORE_VARIABLE,
    prepare_git,
    prepare_session_environment,
    prepare_triton_cache,
    prepare_tuning_store,
)


def _executable(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path.resolve()


def _receipt(root: Path, document: object) -> None:
    receipt = root / TEST_TOOLS_RECEIPT
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(document), encoding="utf-8")


def _rust_locator(root: Path, executable: Path) -> dict[str, str]:
    """Local shape fixture only: no Rust invocation, source identity or provenance claim."""
    return {
        "channel": "TEST_ONLY_fixture",
        "cargo_home": str(root),
        "rustup_home": str(root),
        **{
            name: str(executable)
            for name in (
                "cargo_executable",
                "rustc_executable",
                "rustup_executable",
                "native_linker_executable",
                "native_ld_executable",
                "c_compiler_executable",
            )
        },
    }


class WhenNoTritonCacheIsGiven:
    def should_export_a_private_empty_cache_that_the_session_removes(self) -> None:
        # Given: an environment without a Triton cache variable
        environment: dict[str, str] = {}

        # When: the session prepares it and later releases what it created
        prepared = prepare_session_environment(environment)
        exported = Path(environment[TRITON_CACHE_VARIABLE])
        was_empty = not any(exported.iterdir())
        prepared.release()

        # Then: the exported cache was absolute, empty and owned, and is gone after the session
        assert (exported.is_absolute(), was_empty, prepared.owns_triton_cache) == (True, True, True)
        assert not exported.exists()

    def should_allocate_disjoint_private_caches_when_sessions_overlap_without_cache_var(
        self,
    ) -> None:
        # Given: two overlapping sessions with TRITON_CACHE_DIR unset
        first_env: dict[str, str] = {}
        second_env: dict[str, str] = {}

        # When: both prepare concurrently and the first releases while the second stays active
        first = prepare_session_environment(first_env)
        second = prepare_session_environment(second_env)
        try:
            first_cache = Path(first_env[TRITON_CACHE_VARIABLE])
            second_cache = Path(second_env[TRITON_CACHE_VARIABLE])
            first.release()
            # Then: caches are disjoint and releasing the first leaves the second intact and empty
            assert first_cache != second_cache
            assert not first_cache.exists()
            assert second_cache.is_dir() and not any(second_cache.iterdir())
        finally:
            second.release()
        assert not second_cache.exists()


class WhenAnEmptyOrNewCacheIsGiven:
    @pytest.mark.parametrize(
        "create",
        (
            pytest.param(True, id="existing-empty-directory"),
            pytest.param(False, id="directory-not-created-yet"),
        ),
    )
    def should_export_its_absolute_path_and_keep_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, create: bool
    ) -> None:
        # Given: a relative cache path, created empty or not yet created
        monkeypatch.chdir(tmp_path)
        if create:
            (tmp_path / "given-cache").mkdir()
        environment = {TRITON_CACHE_VARIABLE: "given-cache"}

        # When: the session prepares and releases it
        cache, owned = prepare_triton_cache(environment)
        prepare_session_environment({TRITON_CACHE_VARIABLE: str(cache)}).release()

        # Then: children inherit the absolute path, and the caller's directory is not removed
        assert environment[TRITON_CACHE_VARIABLE] == str(tmp_path / "given-cache")
        assert (owned, cache.exists()) == (False, create)


class WhenAWarmCacheIsGiven:
    @pytest.mark.parametrize(
        "content",
        (
            pytest.param("compiled-kernel", id="cache-with-a-kernel-directory"),
            pytest.param("", id="cache-path-is-a-file"),
        ),
    )
    def should_stop_the_session_before_collection(self, tmp_path: Path, content: str) -> None:
        # Given: a cache path another run already filled (or that is not a directory at all)
        cache = tmp_path / "warm-cache"
        if content:
            (cache / content).mkdir(parents=True)
        else:
            cache.write_bytes(b"")

        # When: the session prepares it
        with pytest.raises(pytest.UsageError) as stopped:
            prepare_triton_cache({TRITON_CACHE_VARIABLE: str(cache)})

        # Then: the session refuses, naming the variable and the directory
        assert f"{TRITON_CACHE_VARIABLE}={cache} is not an empty directory" in str(stopped.value)


class WhenThisSessionRuns:
    def should_run_on_the_absolute_cache_the_session_hook_exported(self) -> None:
        # Given: the process environment of this very session
        exported = os.environ.get(TRITON_CACHE_VARIABLE, "")

        # When: its Triton cache variable is read
        cache = Path(exported)

        # Then: the hook exported an absolute directory path before collection
        assert exported and cache.is_absolute()


class WhenNoTuningStoreIsGiven:
    def should_export_a_private_empty_store_that_the_session_removes(self) -> None:
        # Given: an environment without a tuning store
        environment: dict[str, str] = {}

        # When: the session prepares it and later releases what it created
        prepared = prepare_session_environment(environment)
        exported = Path(environment[TUNING_STORE_VARIABLE])
        was_empty = not any(exported.iterdir())
        prepared.release()

        # Then: launches replay only default tiles from an empty store that ends with the session
        assert (exported.is_absolute(), was_empty, prepared.tuning_store) == (
            True,
            True,
            exported,
        )
        assert not exported.exists()


class WhenATuningStoreIsGiven:
    def should_keep_the_given_store(self, tmp_path: Path) -> None:
        # Given: a caller that names its tuning store
        environment = {TUNING_STORE_VARIABLE: str(tmp_path)}

        # When: the session prepares the tuning store
        created = prepare_tuning_store(environment)

        # Then: the session creates nothing and leaves the caller's store in place
        assert (created, environment[TUNING_STORE_VARIABLE]) == (None, str(tmp_path))


class WhenGitIsAlreadyOnThePath:
    def should_leave_the_path_as_given(self, tmp_path: Path) -> None:
        # Given: a PATH whose only directory holds git, and a repository without a receipt
        tools = tmp_path.resolve() / "tools"
        _executable(tools, "git")
        environment = {"PATH": str(tools)}

        # When: the session prepares git
        prepared = prepare_git(environment, tmp_path / "repository")

        # Then: nothing is added and the PATH is unchanged
        assert (prepared, environment["PATH"]) == (None, str(tools))


class WhenOnlyTheRunnerReceiptNamesGit:
    @pytest.mark.parametrize(
        "optional",
        (
            pytest.param("none", id="git-only"),
            pytest.param("julia", id="git-and-julia"),
            pytest.param("rust", id="git-and-rust"),
            pytest.param("both", id="git-julia-and-rust"),
        ),
    )
    def should_put_a_private_git_only_directory_first_on_the_path(
        self, tmp_path: Path, optional: str
    ) -> None:
        # Given: the closed environment's empty PATH and the runner's receipt for an executable
        root = tmp_path.resolve()
        executable = _executable(root / "host", "recorded-git")
        document: dict[str, object] = {
            "git_executable": str(executable),
            "schema": TEST_TOOLS_SCHEMA,
        }
        if optional in {"julia", "both"}:
            document["julia_executable"] = str(_executable(root / "julia-host", "julia"))
        if optional in {"rust", "both"}:
            document["rust"] = _rust_locator(root, executable)
        _receipt(root, document)
        (root / "empty-path").mkdir()
        environment = {"PATH": str(root / "empty-path")}

        # When: the session prepares git
        directory = prepare_git(environment, root)

        # Then: only a git link to the recorded executable precedes the closed PATH
        found = shutil.which("git", path=environment["PATH"])
        assert directory is not None and found is not None
        assert (found, sorted(entry.name for entry in directory.iterdir())) == (
            str(directory / "git"),
            ["git"],
        )
        assert Path(found).resolve() == executable
        assert environment["PATH"] == os.pathsep.join((str(directory), str(root / "empty-path")))
        shutil.rmtree(directory)


class WhenTheRunnerReceiptIsMalformed:
    @pytest.mark.parametrize(
        "field",
        (
            pytest.param("schema", id="other-schema"),
            pytest.param("extra", id="extra-field"),
            pytest.param("relative", id="relative-executable"),
            pytest.param("link", id="executable-is-a-link"),
            pytest.param("julia-relative", id="relative-julia-executable"),
            pytest.param("julia-type", id="nonstring-julia-executable"),
            pytest.param("rust-field", id="missing-rust-field"),
            pytest.param("rust-host", id="relative-rust-host"),
            pytest.param("rust-root", id="linked-rust-root"),
            pytest.param("rust-channel", id="invalid-rust-channel"),
        ),
    )
    def should_stop_the_session(self, tmp_path: Path, field: str) -> None:
        # Given: an empty PATH and a receipt broken in one way
        root = tmp_path.resolve()
        executable = _executable(root / "host", "recorded-git")
        (root / "host" / "linked-git").symlink_to(executable)
        document: dict[str, object] = {
            "git_executable": str(executable),
            "schema": TEST_TOOLS_SCHEMA,
        }
        if field == "schema":
            document["schema"] = "kamerton.coverage-test-tools/v0"
        elif field == "extra":
            document["python_executable"] = str(executable)
        elif field == "relative":
            document["git_executable"] = "host/recorded-git"
        elif field == "link":
            document["git_executable"] = str(root / "host" / "linked-git")
        elif field == "julia-relative":
            document["julia_executable"] = "host/recorded-julia"
        elif field == "julia-type":
            document["julia_executable"] = None
        else:
            rust = _rust_locator(root, executable)
            if field == "rust-field":
                rust.pop("rustc_executable")
            elif field == "rust-host":
                rust["cargo_executable"] = "cargo"
            elif field == "rust-root":
                alias = root / "linked-root"
                alias.symlink_to(root, target_is_directory=True)
                rust["cargo_home"] = str(alias)
            else:
                rust["channel"] = "../other"
            document["rust"] = rust
        _receipt(root, document)

        # When: the session prepares git
        with pytest.raises(pytest.UsageError) as stopped:
            prepare_git({"PATH": str(root / "host" / "absent")}, root)

        # Then: the session refuses the receipt instead of guessing a git
        assert "coverage" in str(stopped.value)


class WhenNeitherThePathNorAReceiptHasGit:
    def should_leave_the_environment_unchanged(self, tmp_path: Path) -> None:
        # Given: an empty PATH and no runner receipt
        (tmp_path / "empty-path").mkdir()
        environment = {"PATH": str(tmp_path / "empty-path")}

        # When: the session prepares git
        prepared = prepare_git(environment, tmp_path)

        # Then: nothing is added; the tests that need git fail as they would
        assert (prepared, environment) == (None, {"PATH": str(tmp_path / "empty-path")})
