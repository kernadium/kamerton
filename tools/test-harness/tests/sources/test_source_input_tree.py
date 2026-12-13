"""Small real-Git controls for the consumed-input identity boundary."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from benchmark_source_support import _git_executable, stage_fixture_git
from kamerton_benchmark.runtime.source_binding import declared_source_inputs, source_components
from kamerton_smoke.input_ownership import ANSWER_SOURCE_PATHS, input_consumers, is_answer_input
from kamerton_smoke.source_inputs import (
    SourceInputError,
    input_tree_file,
    verified_input_tree,
    verify_input_tree_object,
)

from tools.quality.tests.native_toolchains.answer_fixture_support import (
    OPAQUE_ANSWER,
    answer_fixture_files,
)


def _git(root: Path, *arguments: str, git_executable: Path | None = None) -> str:
    result = subprocess.run(
        (
            str(git_executable if git_executable is not None else _git_executable()),
            "-C",
            str(root),
            *arguments,
        ),
        check=True,
        capture_output=True,
        text=True,
        env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
    )
    return result.stdout.strip()


@pytest.fixture(params=("sha1", "sha256"), ids=("git-sha1", "git-sha256"))
def source_repository(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    root = tmp_path / "source"
    root.mkdir()
    _git(root, "init", "--object-format=" + request.param)
    stage_fixture_git(root)
    _git(root, "config", "user.name", "Source fixture")
    _git(root, "config", "user.email", "source-fixture@example.invalid")
    (root / "src/nested").mkdir(parents=True)
    (root / "src/program.py").write_text("value = 1\n")
    (root / "src/nested/input data").write_bytes(b"exact input\0bytes")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture source")
    return root


_INPUTS = ("src/nested/input data", "src/program.py")


def test_should_keep_registered_python_owners_when_the_live_consumed_closure_is_declared() -> None:
    # Given: the actual registry, layouts and complete tracked Python producer inputs.
    root = Path(__file__).resolve().parents[4]
    components = source_components(root)
    producers = tuple(row for row in components if row.path.parts[:2] == ("src", "python"))
    assert producers
    for producer in producers:
        # When: the unchanged source-binding boundary authenticates its declared owners.
        paths, _ = declared_source_inputs(root, producer.component_id)
        quality_paths = tuple(path for path in paths if path.startswith("tools/quality/src/"))
        # Then: real verifier and runtime-imported leaves both retain the Python owner.
        assert (
            "tools/quality/src/kamerton_quality/architecture_edges/architecture_edges_numeric_owners.py"
            in paths
        )
        assert "tools/quality/src/kamerton_quality/coverage_core/coverage_gate.py" in paths
        assert quality_paths
        assert all(
            producer.component_id in input_consumers(path, components) for path in quality_paths
        )


@pytest.fixture
def external_answer_source(
    source_repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, tuple[str, ...]]:
    """Real committed source selectors and separately placed authored data, not engine evidence."""
    external = tmp_path / "answers"
    files, members = answer_fixture_files()
    for logical, payload in files.items():
        selected = external if is_answer_input(logical) else source_repository
        path = selected / logical
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload.encode() if isinstance(payload, str) else payload)
    _git(source_repository, "add", ".")
    _git(source_repository, "commit", "-m", "fixture current data selectors")
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(external))
    return source_repository, external, tuple(sorted((*_INPUTS, *ANSWER_SOURCE_PATHS, *members)))


def test_should_record_real_data_when_committed_source_selects_an_external_answer_store(
    external_answer_source: tuple[Path, Path, tuple[str, ...]],
) -> None:
    # Given: source contains the selectors but no answer payloads in its commit.
    root, external, paths = external_answer_source
    commit = _git(root, "rev-parse", "HEAD")
    assert _git(root, "ls-tree", "-r", "--name-only", "HEAD", "docs/evidence/goldens") == ""
    # When: the ordinary source owner records its exact actual consumed-input tree.
    observed = verified_input_tree(root, paths)
    verify_input_tree_object(root, observed.tree, paths)
    # Then: the runtime tree retains real authenticated data without forging a source commit.
    assert observed.commit == commit == _git(root, "rev-parse", "HEAD")
    for logical in paths:
        if is_answer_input(logical):
            assert (
                input_tree_file(root, observed.tree, logical) == (external / logical).read_bytes()
            )
    assert _git(root, "status", "--porcelain") == ""


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("changed", id="same-size-data-corruption"),
        pytest.param("missing", id="missing-data"),
        pytest.param("symlink", id="symlink-data"),
        pytest.param("source", id="changed-source-selector"),
        pytest.param("unreferenced", id="unreferenced-well-formed-cas"),
        pytest.param("ignored-source", id="ignored-csharp-source"),
    ),
)
def test_should_refuse_invalid_input_when_external_answers_do_not_authenticate_source(
    external_answer_source: tuple[Path, Path, tuple[str, ...]], fault: str
) -> None:
    # Given: a complete current data selection bound to immutable source metadata.
    root, external, paths = external_answer_source
    logical = next(
        path
        for path in paths
        if is_answer_input(path) and (external / path).read_bytes() == OPAQUE_ANSWER
    )
    target = external / logical
    # When: data custody, membership or source authentication is deliberately violated.
    if fault == "changed":
        target.write_bytes(bytes([OPAQUE_ANSWER[0] ^ 1]) + OPAQUE_ANSWER[1:])
    elif fault == "missing":
        target.unlink()
    elif fault == "symlink":
        outside = external.parent / "aliased-data"
        outside.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(outside)
    elif fault == "source":
        selector = root / ANSWER_SOURCE_PATHS[0]
        selector.write_bytes(selector.read_bytes() + b" ")
    elif fault == "unreferenced":
        logical = "docs/evidence/goldens/v1/objects/sha256/ab/" + "ab" * 32
        paths = tuple(sorted((*paths, logical)))
    else:
        logical = "src/ignored.cs"
        (root / logical).write_text("class Ignored {}")
        (root / ".git/info/exclude").write_text(logical + "\n")
        paths = tuple(sorted((*paths, logical)))
    # Then: data never becomes a generic ignored/source exemption or an observed expectation.
    with pytest.raises(SourceInputError):
        verified_input_tree(root, paths)


def test_should_use_the_prepared_locator_when_fixture_source_is_queried_under_closed_path(
    source_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: committed fixture source and its normally staged, non-authoritative Git locator.
    expected = verified_input_tree(source_repository, _INPUTS, git_executable=_git_executable())
    monkeypatch.setenv("PATH", "")
    # When: the unchanged production default resolves the fixture's own closed-PATH host.
    actual = verified_input_tree(source_repository, _INPUTS)
    # Then: source objects stay independently verified without widening the empty child PATH.
    assert actual == expected and os.environ["PATH"] == ""
    assert _git(source_repository, "status", "--porcelain", "--", "build") == ""


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("contents", id="consumed-content"),
        pytest.param("name", id="consumed-name"),
        pytest.param("mode", id="consumed-executable-mode"),
    ),
)
def test_should_change_tree_when_a_consumed_git_entry_changes(
    source_repository: Path,
    change: str,
) -> None:
    # Given: a clean source tree whose complete consumed projection equals its Git tree.
    root = source_repository
    original = verified_input_tree(root, _INPUTS, git_executable=_git_executable())
    expected = _git(root, "rev-parse", "HEAD^{tree}")
    paths: tuple[str, ...] = _INPUTS
    # When: one consumed entry changes and the actual successor is committed.
    path = root / "src/program.py"
    if change == "contents":
        path.write_text("value = 2\n")
    elif change == "name":
        path.rename(root / "src/renamed.py")
        paths = (_INPUTS[0], "src/renamed.py")
    else:
        path.chmod(0o755)
    _git(root, "add", ".")
    _git(root, "commit", "-m", "changed fixture input")
    changed = verified_input_tree(root, paths, git_executable=_git_executable())
    # Then: exact Git names/modes/content participate, and the native Git identities agree.
    assert original.tree == expected
    assert changed.tree == _git(root, "rev-parse", "HEAD^{tree}")
    assert changed.tree != original.tree
    assert changed.commit != original.commit
    assert changed.file_count == len(_INPUTS)


def test_should_keep_tree_when_only_a_nonconsumed_committed_file_changes(
    source_repository: Path,
) -> None:
    # Given: actual consumed inputs, kept separately from the commit identity.
    root = source_repository
    before = verified_input_tree(root, _INPUTS, git_executable=_git_executable())
    # When: documentation/results outside that closure are added to the same repository.
    (root / "notes.txt").write_text("not consumed by this fixture build\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture non-input")
    after = verified_input_tree(root, _INPUTS, git_executable=_git_executable())
    # Then: the consumed identity stays exact without writing custom Git objects or refs.
    assert after.tree == before.tree
    assert after.commit != before.commit
    assert after.object_format == before.object_format
    assert after.file_count == before.file_count == len(_INPUTS)
    assert _git(root, "for-each-ref", "--format=%(refname)", "refs/kamerton/source-inputs/") == ""


@pytest.mark.parametrize("recompute", (False, True), ids=("missing-tree", "recomputed-tree"))
def test_should_verify_runtime_tree_when_a_transport_clone_materializes_the_subset(
    source_repository: Path, tmp_path: Path, recompute: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a derived subset unlike any reachable committed tree, and a genuine transport clone.
    root = source_repository
    git_executable = _git_executable()
    monkeypatch.setenv("PATH", "")
    (root / "src/program.py").rename(root / "src/transport_program.py")
    (root / "notes.txt").write_text("outside the consumed runtime inputs\n")
    _git(root, "add", ".", git_executable=git_executable)
    _git(root, "commit", "-m", "distinct runtime subset fixture", git_executable=git_executable)
    paths = (_INPUTS[0], "src/transport_program.py")
    original = verified_input_tree(root, paths, git_executable=git_executable)
    clone = tmp_path / "transport-clone"
    _git(root, "clone", "--no-local", "--", str(root), str(clone), git_executable=git_executable)
    assert not (clone / ".git/objects/info/alternates").exists()
    assert (
        _git(
            clone,
            "for-each-ref",
            "--format=%(refname)",
            "refs/kamerton/source-inputs/",
            git_executable=git_executable,
        )
        == ""
    )
    # When: runtime inputs are optionally recomputed locally, never assumed to travel with Git.
    if recompute:
        captured = verified_input_tree(clone, paths, git_executable=git_executable)
        assert captured.tree == original.tree
    # Then: missing objects refuse with a remedy; recomputed exact identities verify normally.
    if recompute:
        verify_input_tree_object(clone, original.tree, paths, git_executable=git_executable)
    else:
        with pytest.raises(SourceInputError, match=r"absent in this clone.*Recompute"):
            verify_input_tree_object(clone, original.tree, paths, git_executable=git_executable)


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("dirty", id="dirty-consumed-bytes"),
        pytest.param("mode", id="dirty-consumed-mode"),
        pytest.param("staged", id="staged-consumed-input"),
        pytest.param("untracked", id="untracked-consumed-input"),
        pytest.param("ignored", id="ignored-consumed-input"),
        pytest.param("symlink", id="consumed-symlink"),
    ),
)
def test_should_refuse_identity_when_a_consumed_input_is_not_exact_committed_source(
    source_repository: Path,
    fault: str,
) -> None:
    # Given: known committed inputs and one adjacent invalid source state.
    root = source_repository
    path = root / "src/program.py"
    paths: tuple[str, ...] = _INPUTS
    if fault in ("dirty", "staged"):
        path.write_text("changed source\n")
        if fault == "staged":
            _git(root, "add", ".")
            path.write_text("value = 1\n")
    elif fault == "mode":
        path.chmod(0o755)
    elif fault in ("untracked", "ignored"):
        path = root / "src/new-input"
        path.write_text("consumed but absent from commit\n")
        paths = ("src/nested/input data", "src/new-input", "src/program.py")
        if fault == "ignored":
            (root / ".gitignore").write_text("src/new-input\n")
    else:
        path.unlink()
        path.symlink_to("nested/input data")
    # When: source authentication runs instead of trusting a supplied environment identity.
    with pytest.raises(SourceInputError):
        verified_input_tree(root, paths, git_executable=_git_executable())
    # Then: no tree is issued for untracked/ignored/dirty or redirected consumed input.
    assert _git(root, "rev-parse", "HEAD")


def test_should_ignore_repository_selector_environment_when_verifying_actual_source(
    source_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual committed source plus a caller attempting to redirect Git reads.
    expected = _git(source_repository, "rev-parse", "HEAD^{tree}")
    monkeypatch.setenv("GIT_DIR", "/absent/caller-assertion")
    monkeypatch.setenv("KAMERTON_SOURCE_TREE", "f" * 40)
    # When: source identity is reconstructed from the explicit source root.
    observed = verified_input_tree(source_repository, _INPUTS, git_executable=_git_executable())
    # Then: neither ambient repository selectors nor a claimed tree replace actual Git objects.
    assert observed.tree == expected
    assert observed.tree != os.environ["KAMERTON_SOURCE_TREE"]
