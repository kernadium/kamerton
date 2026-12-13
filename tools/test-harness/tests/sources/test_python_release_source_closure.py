"""Complete commit-closure controls for Python release source binding."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmark_source_support import (
    _git_executable,
    declare_synthetic_inputs,
    permit_source_git_only,
    stage_fixture_git,
)
from benchmark_support import run_git
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_string,
)
from kamerton_benchmark.runtime import source_binding
from kamerton_benchmark.runtime.benchmark_source_tree import verified_input_tree

from sources.test_source_input_tree import _git

_OPTIONAL_MODULE = "src/python/jax/src/kamerton_jax/optional_module.py"
_ORDINARY_MODULE = "src/python/jax/src/kamerton_jax/ordinary_module.py"
_SYMLINK_MODULE = "src/python/jax/src/kamerton_jax/optional_link.py"
_MOVED_DESTINATION = "notes/optional_module.py"
_MOVED_SYMLINK_DESTINATION = "notes/optional_link.py"
_UNRELATED_STAGED = "notes/unrelated_staged.txt"
_UNRELATED_TARGET = "notes/unrelated_target.txt"
_UNRELATED_LINK = "notes/unrelated_link.txt"
_LOCK_PATHS = (
    "requirements/python_jax-rocm-runtime.lock.txt",
    "requirements/quality.lock.txt",
)


def _seed_python_jax_tree(root: Path) -> None:
    for lock_path in _LOCK_PATHS:
        target = root / lock_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"synthetic lock for {lock_path}\n".encode())
    registry = root / "spec/quality-gates.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_bytes(canonical_json_bytes({"components": []}))
    declare_synthetic_inputs(root, "python_jax", _LOCK_PATHS)


def _init_fixture_repo(root: Path) -> None:
    run_git(root, "init", "--quiet")
    run_git(root, "config", "user.name", "Synthetic release fixture")
    run_git(root, "config", "user.email", "release@example.invalid")
    stage_fixture_git(root)
    run_git(root, "add", ".")


def _python_release_repo(
    root: Path, *, include_owner_symlink: bool = False, include_unrelated_symlink: bool = False
) -> str:
    _seed_python_jax_tree(root)
    optional = root / _OPTIONAL_MODULE
    optional.write_text("OPTIONAL_VALUE = 1\n", encoding="utf-8")
    if include_owner_symlink:
        ordinary = root / _ORDINARY_MODULE
        ordinary.write_text("ORDINARY_VALUE = 2\n", encoding="utf-8")
        (root / _SYMLINK_MODULE).symlink_to("ordinary_module.py")
    if include_unrelated_symlink:
        unrelated_target = root / _UNRELATED_TARGET
        unrelated_target.parent.mkdir(parents=True, exist_ok=True)
        unrelated_target.write_text("unrelated target\n", encoding="utf-8")
        (root / _UNRELATED_LINK).symlink_to("unrelated_target.txt")
    _init_fixture_repo(root)
    run_git(root, "commit", "--quiet", "-m", "commit python engine with optional module")
    return _git(root, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    "include_public_commit",
    [
        pytest.param(True, id="with-public-commit"),
        pytest.param(False, id="without-public-commit"),
    ],
)
def test_should_refuse_python_source_binding_when_committed_module_is_staged_moved_out(
    tmp_path: Path, include_public_commit: bool
) -> None:
    # Given: a committed optional Python module staged-moved outside the engine owner root.
    commit = _python_release_repo(tmp_path)
    (tmp_path / _MOVED_DESTINATION).parent.mkdir(parents=True, exist_ok=True)
    run_git(tmp_path, "mv", _OPTIONAL_MODULE, _MOVED_DESTINATION)
    # When: capturing live source binding with or without the committed public_commit.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(
            tmp_path,
            "python_jax",
            git_executable=_git_executable(),
            public_commit=commit if include_public_commit else None,
        )
    # Then: capture refuses the incomplete owner-scoped closure instead of dropping the module.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


@pytest.mark.parametrize(
    "include_public_commit",
    [
        pytest.param(True, id="with-public-commit"),
        pytest.param(False, id="without-public-commit"),
    ],
)
def test_should_refuse_python_source_binding_when_committed_owner_symlink_is_staged_moved_out(
    tmp_path: Path, include_public_commit: bool
) -> None:
    # Given: a tracked symlink committed inside engine src/ and staged-moved outside engine src/.
    commit = _python_release_repo(tmp_path, include_owner_symlink=True)
    (tmp_path / _MOVED_SYMLINK_DESTINATION).parent.mkdir(parents=True, exist_ok=True)
    run_git(tmp_path, "mv", _SYMLINK_MODULE, _MOVED_SYMLINK_DESTINATION)
    # When: capturing live source binding with or without the committed public_commit.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(
            tmp_path,
            "python_jax",
            git_executable=_git_executable(),
            public_commit=commit if include_public_commit else None,
        )
    # Then: staging a symlink move never turns an inadmissible commit into an admissible binding.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_release_source_when_claimed_commit_contains_dropped_python_module(
    tmp_path: Path,
) -> None:
    # Given: a clean binding truncated to omit an optional module present in the claimed commit.
    commit = _python_release_repo(tmp_path)
    clean_binding = source_binding.capture_source_binding(
        tmp_path,
        "python_jax",
        git_executable=_git_executable(),
        public_commit=commit,
    )
    full_paths = [
        require_string(item, "input path")
        for item in require_array(clean_binding["source_input_paths"], "input paths")
    ]
    assert _OPTIONAL_MODULE in full_paths
    truncated_paths = tuple(item for item in full_paths if item != _OPTIONAL_MODULE)
    subset_tree = verified_input_tree(
        tmp_path,
        truncated_paths,
        revision=commit,
        verify_worktree=False,
        git_executable=_git_executable(),
    )
    truncated_binding: JsonObject = {
        **clean_binding,
        "source_tree": subset_tree.tree,
        "source_input_paths": list(truncated_paths),
    }
    # When: release verification inspects the truncated binding against the claimed public commit.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_release_source(tmp_path, "python_jax", truncated_binding)
    # Then: verification refuses the subset because the claimed commit owns the dropped module.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_release_source_when_claimed_commit_contains_owner_symlink(
    tmp_path: Path,
) -> None:
    # Given: a binding covering regular files of a commit that also contains an owner symlink.
    clean_dir = tmp_path / "clean"
    symlink_dir = tmp_path / "with_symlink"
    clean_dir.mkdir()
    symlink_dir.mkdir()
    clean_commit = _python_release_repo(clean_dir)
    clean_binding = source_binding.capture_source_binding(
        clean_dir,
        "python_jax",
        git_executable=_git_executable(),
        public_commit=clean_commit,
    )
    symlink_commit = _python_release_repo(symlink_dir, include_owner_symlink=True)
    regular_paths = tuple(
        sorted(
            {
                *(
                    require_string(item, "input path")
                    for item in require_array(clean_binding["source_input_paths"], "input paths")
                ),
                _ORDINARY_MODULE,
            },
            key=lambda item: item.encode("utf-8"),
        )
    )
    subset_tree = verified_input_tree(
        symlink_dir,
        regular_paths,
        revision=symlink_commit,
        verify_worktree=False,
        git_executable=_git_executable(),
    )
    truncated_binding: JsonObject = {
        **clean_binding,
        "source_commit": symlink_commit,
        "source_tree": subset_tree.tree,
        "source_input_paths": list(regular_paths),
    }
    # When: release verification checks the binding against the symlink-containing public commit.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_release_source(symlink_dir, "python_jax", truncated_binding)
    # Then: unsupported mode 120000 entries inside the owner set are refused on release replay.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"


def test_should_accept_python_release_source_when_unrelated_staged_file_and_symlink_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a committed Python engine with an unrelated committed symlink and staged file outside
    # its owner scope.
    commit = _python_release_repo(tmp_path, include_unrelated_symlink=True)
    unrelated = tmp_path / _UNRELATED_STAGED
    unrelated.parent.mkdir(parents=True, exist_ok=True)
    unrelated.write_text("unrelated staged documentation\n", encoding="utf-8")
    run_git(tmp_path, "add", _UNRELATED_STAGED)
    # When: capturing and replaying release source binding with immutable Git replay checks.
    binding = source_binding.capture_source_binding(
        tmp_path,
        "python_jax",
        git_executable=_git_executable(),
        public_commit=commit,
    )
    queries = permit_source_git_only(monkeypatch)
    source_binding.verify_release_source(tmp_path, "python_jax", binding)
    # Then: the complete Python closure binds cleanly without rejecting unrelated links or files.
    paths = [
        require_string(item, "input path")
        for item in require_array(binding["source_input_paths"], "input paths")
    ]
    assert _OPTIONAL_MODULE in paths
    assert _UNRELATED_STAGED not in paths
    assert _UNRELATED_LINK not in paths
    assert binding["source_commit"] == commit
    assert queries


def _replace_with_symlink(target: Path, destination: Path) -> None:
    if target.exists():
        for child in sorted(target.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        target.rmdir()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(destination)


def _attach_owned_root_gitlink(root: Path, outside: Path) -> None:
    sub = outside / "subrepo"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "mod.py").write_text("SUB = 1\n", encoding="utf-8")
    run_git(sub, "init", "--quiet")
    run_git(sub, "config", "user.name", "Sub")
    run_git(sub, "config", "user.email", "sub@example.invalid")
    run_git(sub, "add", ".")
    run_git(sub, "commit", "--quiet", "-m", "sub")
    sub_oid = _git(sub, "rev-parse", "HEAD")
    run_git(root, "rm", "-rf", "--ignore-unmatch", "--quiet", "src/python/shared/src")
    run_git(
        root,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{sub_oid},src/python/shared/src",
    )


def _install_boundary_symlink(root: Path, outside: Path, case: str) -> None:
    if case in {"owned-root-symlink", "owned-root-symlink-moved"}:
        ext_pkg = outside / "shared/kamerton_python_shared"
        ext_pkg.mkdir(parents=True, exist_ok=True)
        (ext_pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        _replace_with_symlink(root / "src/python/shared/src", outside / "shared")
    elif case == "ancestor-dir-symlink":
        ext_q = outside / "quality/src"
        ext_q.mkdir(parents=True, exist_ok=True)
        (ext_q / "extra.py").write_text("EXTRA = 1\n", encoding="utf-8")
        _replace_with_symlink(root / "tools/quality", outside / "quality")
    elif case == "requirements-dir-symlink":
        ext_req = outside / "reqs"
        ext_req.mkdir(parents=True, exist_ok=True)
        for lock_path in _LOCK_PATHS:
            src_lock = root / lock_path
            (ext_req / src_lock.name).write_bytes(src_lock.read_bytes())
        _replace_with_symlink(root / "requirements", ext_req)


def _prepare_boundary_link_repo(root: Path, case: str) -> str:
    outside = root.parent / f"{root.name}_outside"
    outside.mkdir(parents=True, exist_ok=True)
    _seed_python_jax_tree(root)
    _install_boundary_symlink(root, outside, case)
    _init_fixture_repo(root)
    if case == "owned-root-gitlink":
        _attach_owned_root_gitlink(root, outside)
    run_git(root, "commit", "--quiet", "-m", f"commit {case}")
    commit = _git(root, "rev-parse", "HEAD")
    if case == "owned-root-symlink-moved":
        (root / "notes").mkdir(parents=True, exist_ok=True)
        run_git(root, "mv", "src/python/shared/src", "notes/moved_link")
    return commit


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("owned-root-symlink", id="owned-root-120000-symlink"),
        pytest.param("owned-root-symlink-moved", id="owned-root-120000-staged-move"),
        pytest.param("ancestor-dir-symlink", id="ancestor-dir-120000-symlink"),
        pytest.param("requirements-dir-symlink", id="requirements-120000-symlink"),
        pytest.param("owned-root-gitlink", id="owned-root-160000-gitlink"),
    ],
)
def test_should_refuse_boundary_symlink_or_gitlink_when_python_source_is_captured_or_replayed(
    tmp_path: Path, case: str
) -> None:
    # Given: a committed Python repository with a symlink or gitlink at an owner root,
    # requirements directory, or ancestor directory.
    repo = tmp_path / "repo"
    repo.mkdir()
    commit = _prepare_boundary_link_repo(repo, case)
    # When: capturing live source binding against the repository.
    with pytest.raises(BenchmarkError) as capture_failure:
        source_binding.capture_source_binding(
            repo,
            "python_jax",
            git_executable=_git_executable(),
            public_commit=commit,
        )
    assert capture_failure.value.code == "BENCH_ENGINE_SOURCE"
    # And: replaying a subset tree against the boundary-link public commit via release check.
    clean_repo = tmp_path / "clean"
    clean_repo.mkdir()
    clean_commit = _python_release_repo(clean_repo)
    clean_binding = source_binding.capture_source_binding(
        clean_repo,
        "python_jax",
        git_executable=_git_executable(),
        public_commit=clean_commit,
    )
    existing_paths = tuple(
        path
        for path in (
            require_string(item, "input path")
            for item in require_array(clean_binding["source_input_paths"], "input paths")
        )
        if not path.startswith(("src/python/shared/src/", "requirements/"))
        and path != _OPTIONAL_MODULE
    )
    subset_tree = verified_input_tree(
        repo,
        existing_paths,
        revision=commit,
        verify_worktree=False,
        git_executable=_git_executable(),
    )
    replay_binding: JsonObject = {
        **clean_binding,
        "source_commit": commit,
        "source_tree": subset_tree.tree,
        "source_input_paths": list(existing_paths),
    }
    with pytest.raises(BenchmarkError) as replay_failure:
        source_binding.verify_release_source(repo, "python_jax", replay_binding)
    # Then: both live capture and release replay refuse boundary symlinks and gitlinks.
    assert replay_failure.value.code == "BENCH_ENGINE_SOURCE"


def test_should_refuse_staged_ancestor_symlink_when_commit_tree_is_clean(tmp_path: Path) -> None:
    # Given: a clean committed Python repo with an uncommitted staged symlink at tools/quality.
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_quality/src"
    outside.mkdir(parents=True)
    (outside / "extra.py").write_text("EXTRA = 1\n", encoding="utf-8")
    commit = _python_release_repo(repo)
    (repo / "tools/quality").parent.mkdir(parents=True, exist_ok=True)
    (repo / "tools/quality").symlink_to(tmp_path / "outside_quality")
    run_git(repo, "add", "tools/quality")
    # When: capturing source binding from the worktree index.
    with pytest.raises(BenchmarkError) as failure:
        source_binding.capture_source_binding(
            repo,
            "python_jax",
            git_executable=_git_executable(),
            public_commit=commit,
        )
    # Then: a staged boundary symlink cannot slip past live index enumeration.
    assert failure.value.code == "BENCH_ENGINE_SOURCE"
