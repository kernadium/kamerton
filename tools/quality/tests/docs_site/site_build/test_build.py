"""Contained deterministic documentation builds, not benchmark evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

import pytest
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.output import check_site, prune_previous, write_site
from kamerton_quality.docs_site.pages import current_engines
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.reader import _released_code

from tools.quality.tests.docs_site.build_test_support import (
    create_docs_repository,
    wrote_nothing,
)
from tools.quality.tests.docs_site.results.test_preview_results import (
    _git,
    commit_synthetic_forward_result,
)

_ROOT = Path(__file__).resolve().parents[5]


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    return create_docs_repository(tmp_path)


def test_should_reproduce_the_site_when_current_declared_inputs_are_unchanged(
    repository: Path,
) -> None:
    # Given: current source content and a small explicitly synthetic engine registry.
    expected = products(repository)
    # When: the site is built and checked through its real production entrypoints.
    output, _ = write_site(repository, Path("build/docs-site"))
    check_site(repository, Path("build/docs-site"))
    # Then: every byte reproduces, the current roster is reflected, and results stay empty.
    assert expected == products(repository)
    assert (output / "engine-python-jax.html").is_file()
    assert json.loads((output / "build-manifest.json").read_bytes())["engine_count"] == len(
        current_engines(repository)
    )
    results = json.loads((output / "results.json").read_bytes())
    assert results["results"] == [] and results["publication_eligible"] is False
    assert (output / "LICENSE").read_bytes() == (repository / "LICENSE").read_bytes()
    assert (output / "NOTICE").read_bytes() == (repository / "NOTICE").read_bytes()


_GROUP_WORLD_RX = 0o055
_PRIVATE_DIR_MODE = 0o700


@pytest.mark.parametrize(
    ("mask", "expected_dir_mode", "expected_file_mode", "group_world_readable"),
    [
        pytest.param(0o022, 0o755, 0o644, True, id="group-and-world-readable"),
        pytest.param(0o027, 0o750, 0o640, False, id="group-only-umask"),
    ],
)
def test_should_respect_process_umask_when_site_output_is_staged(
    repository: Path,
    mask: int,
    expected_dir_mode: int,
    expected_file_mode: int,
    group_world_readable: bool,
) -> None:
    # Given: a known process umask applied before staging the site.
    previous_mask = os.umask(mask)
    # When: the real builder stages and adopts the output directory alongside host control probes.
    try:
        output, _ = write_site(repository, Path("build/docs-site"))
        probe_dir, probe_file = output.parent / ".umask-dir", output.parent / ".umask-file"
        probe_dir.mkdir(mode=0o777)
        probe_file.write_bytes(b"")
    finally:
        os.umask(previous_mask)
    # Then: staged directories and files match host umask/ACL creation semantics, never 0o700.
    root_mode, nested_mode, file_mode, dir_probe, file_probe = (
        stat.S_IMODE(path.stat().st_mode) & 0o777
        for path in (output, output / "assets", output / "index.html", probe_dir, probe_file)
    )
    probe_dir.rmdir()
    probe_file.unlink()
    assert (root_mode, nested_mode, file_mode) == (dir_probe, dir_probe, file_probe)
    assert root_mode != _PRIVATE_DIR_MODE
    try:
        has_default_acl = bool(os.getxattr(output.parent, "system.posix_acl_default"))
    except AttributeError, OSError:
        has_default_acl = False
    if not has_default_acl:
        assert (root_mode, file_mode) == (expected_dir_mode, expected_file_mode)
        assert (root_mode & _GROUP_WORLD_RX == _GROUP_WORLD_RX) is group_world_readable


def test_should_preserve_previous_output_when_an_owned_site_is_rebuilt(repository: Path) -> None:
    # Given: one complete owned generated artifact.
    output, _ = write_site(repository, Path("build/docs-site"))
    original = (output / "index.html").read_bytes()
    # When: another verified build is adopted.
    write_site(repository, Path("build/docs-site"))
    previous = list(output.parent.glob("docs-site.previous-*"))
    # Then: the prior artifact is recoverable, not recursively deleted.
    assert len(previous) == 1 and (previous[0] / "index.html").read_bytes() == original


def _previous(repository: Path) -> list[Path]:
    return sorted((repository / "build").glob("docs-site.previous-*"))


def test_should_keep_previous_site_when_only_the_manifest_version_is_unrecognized(
    tmp_path: Path,
) -> None:
    # Given: two otherwise identical complete site manifests, with one unsupported version.
    output = tmp_path / "site"
    previous = [tmp_path / f"site.previous-{version}" for version in (2, 3)]
    for version, folder in enumerate(previous, start=2):
        folder.mkdir()
        (folder / "index.html").write_bytes(b"page")
        manifest = {
            "schema": f"kamerton.docs-site-build/v{version}",
            "outputs": {"index.html": hashlib.sha256(b"page").hexdigest()},
        }
        (folder / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # When: the builder prunes its older outputs.
    left = prune_previous(output, tmp_path / "site.previous-current")
    # Then: only the supported version proves ownership; the other site stays intact.
    assert left == (previous[1],)
    assert not previous[0].exists()
    assert (previous[1] / "index.html").read_bytes() == b"page"


def test_should_keep_exactly_one_previous_output_when_owned_sites_are_rebuilt(
    repository: Path,
) -> None:
    # Given: two earlier owned builds, so one previous copy already exists.
    write_site(repository, Path("build/docs-site"))
    write_site(repository, Path("build/docs-site"))
    older = _previous(repository)
    # When: a third build is adopted.
    _, left = write_site(repository, Path("build/docs-site"))
    # Then: the older provably owned copy is gone and exactly one previous copy remains.
    assert left == () and len(older) == 1
    assert len(_previous(repository)) == 1 and not older[0].exists()


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param("unowned", id="no-manifest"),
        pytest.param("extra", id="extra-file"),
        pytest.param("changed", id="changed-file"),
        pytest.param("linked", id="symlink-inside"),
        pytest.param("empty", id="empty-folder"),
    ],
)
def test_should_leave_a_previous_copy_when_it_is_not_provably_a_builder_output(
    repository: Path, spoil: str
) -> None:
    # Given: an older previous copy that is unowned, has an extra or changed file, or a symlink.
    write_site(repository, Path("build/docs-site"))
    write_site(repository, Path("build/docs-site"))
    (older,) = _previous(repository)
    if spoil == "unowned":
        (older / "build-manifest.json").unlink()
    elif spoil == "extra":
        (older / "notes.txt").write_text("mine", encoding="utf-8")
    elif spoil == "changed":
        (older / "index.html").write_text("edited", encoding="utf-8")
    elif spoil == "empty":
        (older / "assets/kept-by-hand").mkdir()
    else:
        (older / "assets/elsewhere").symlink_to(repository / "tools", target_is_directory=True)
    before = sorted(path.relative_to(older).as_posix() for path in older.rglob("*"))
    # When: another build is adopted.
    _, left = write_site(repository, Path("build/docs-site"))
    # Then: the doubtful copy is reported and left exactly as it was, and nothing it links to moves.
    assert left == (older,)
    assert sorted(path.relative_to(older).as_posix() for path in older.rglob("*")) == before
    assert (repository / "tools/docs-site/README.md").is_file()


def test_should_leave_a_previous_copy_when_it_is_a_symlink(
    repository: Path, tmp_path: Path
) -> None:
    # Given: a previous-copy name that is a symlink to an owned-looking site elsewhere.
    write_site(repository, Path("build/docs-site"))
    elsewhere = tmp_path / "elsewhere"
    (repository / "build/docs-site").rename(elsewhere)
    write_site(repository, Path("build/docs-site"))
    link = repository / "build/docs-site.previous-link"
    link.symlink_to(elsewhere, target_is_directory=True)
    before = sorted(path.name for path in elsewhere.rglob("*"))
    # When: another build is adopted.
    _, left = write_site(repository, Path("build/docs-site"))
    # Then: the link is reported and left, and nothing is deleted through it.
    assert link in left and link.is_symlink()
    assert sorted(path.name for path in elsewhere.rglob("*")) == before


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(".", id="repository-root"),
        pytest.param("build", id="broad-build-root"),
        pytest.param("../outside", id="outside-root"),
    ],
)
def test_should_refuse_broad_output_when_the_requested_path_is_not_owned(
    repository: Path, target: str
) -> None:
    # Given: an output spelling that is not a contained generated child.
    supplied = Path(target)
    # When: the real builder validates it before writing.
    with pytest.raises(ValueError, match="contained child"):
        write_site(repository, supplied)
    # Then: an invalid destination has not caused output creation.
    assert wrote_nothing(repository)


def test_should_refuse_unowned_directory_when_an_existing_output_has_no_manifest(
    repository: Path,
) -> None:
    # Given: user-owned content at the otherwise valid destination.
    output = repository / "build/docs-site"
    output.mkdir(parents=True)
    original = output / "user.txt"
    original.write_text("keep me", encoding="utf-8")
    # When: the builder checks ownership before adoption.
    with pytest.raises(ValueError, match="not an owned"):
        write_site(repository, Path("build/docs-site"))
    # Then: no user file was removed or overwritten.
    assert original.read_text(encoding="utf-8") == "keep me"


def test_should_refuse_redirected_output_when_build_has_a_symlink_ancestor(
    repository: Path, tmp_path: Path
) -> None:
    # Given: a build-root redirect into a separate directory.
    target = tmp_path / "outside"
    target.mkdir()
    (repository / "build").rename(target / "tools")
    (repository / "build").symlink_to(target, target_is_directory=True)
    # When: output containment is checked without following the redirect.
    with pytest.raises(ValueError, match="symlink"):
        write_site(repository, Path("build/docs-site"))
    # Then: no generated site was written outside the declared owner.
    assert not (target / "docs-site").exists()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("changed", id="changed-byte"),
        pytest.param("extra", id="extra-file"),
        pytest.param("symlink", id="redirected-asset"),
    ],
)
def test_should_refuse_stale_output_when_a_generated_product_changes(
    repository: Path, mutation: str
) -> None:
    # Given: a verified artifact built from the declared inputs.
    output, _ = write_site(repository, Path("build/docs-site"))
    # When: a product is changed, added or redirected.
    if mutation == "changed":
        (output / "index.html").write_text("changed", encoding="utf-8")
    elif mutation == "extra":
        (output / "extra.html").write_text("extra", encoding="utf-8")
    else:
        (output / "redirect").symlink_to(repository, target_is_directory=True)
    # Then: compare-and-check refuses rather than updating an identity to hide the change.
    with pytest.raises(ValueError):
        check_site(repository, Path("build/docs-site"))


def test_should_refuse_source_escape_when_a_document_is_a_symlink(
    repository: Path, tmp_path: Path
) -> None:
    # Given: an outside file that must not be read into a documentation artifact.
    target = tmp_path / "outside.md"
    target.write_text("not a product input", encoding="utf-8")
    (repository / "tools/docs-site/content/redirect.md").symlink_to(target)
    # When: the complete declared read set is authenticated before page loading.
    with pytest.raises(ValueError, match=r"symlink|escapes"):
        products(repository)
    # Then: no generated output exists.
    assert wrote_nothing(repository)


def test_should_render_and_verify_site_when_pinned_result_projection_is_supplied(
    repository: Path, tmp_path: Path
) -> None:
    # Given: a documentation repository and a pinned synthetic forward result commit.
    (repository / "VERSION").write_text("0.1.0\n", encoding="ascii")
    root = repository / "benchmarks"
    profiles = root / "profiles"
    profiles.mkdir(exist_ok=True)
    shutil.copy2(_ROOT / "benchmarks/comparison-anchors.json", root)
    shutil.copy2(_ROOT / "benchmarks/profiles/network-2-batch1.json", profiles)
    shutil.copy2(_ROOT / "benchmarks/profiles/network-2-batch16384.json", profiles)
    shutil.copy2(_ROOT / "benchmarks/profiles/training-network-2-batch16384-adamw32.json", profiles)
    plans = root / "plans"
    plans.mkdir(exist_ok=True)
    definition = json.loads((root / "benchmark-definition.json").read_bytes())
    allowed_plans = {entry["path"] for entry in definition["timing_plans"]}
    for plan_file in plans.glob("*-forward-session.json"):
        if plan_file.relative_to(repository).as_posix() not in allowed_plans:
            plan_file.unlink()
    anchors = plans / "comparison-anchors"
    anchors.mkdir(exist_ok=True)
    for anchor_file in (_ROOT / "benchmarks/plans/comparison-anchors").glob("*.json"):
        shutil.copy2(anchor_file, anchors / anchor_file.name)
    checkout = tmp_path / "results-repo"
    checkout.mkdir()
    pin = commit_synthetic_forward_result(checkout)
    # When: the site is built and verified against the pinned commit.
    output, _ = write_site(repository, Path("build/docs-site"), pin)
    check_site(repository, Path("build/docs-site"), pin)
    # Then: the rendered results page and manifest record only the pinned revision and reject drift.
    html = (output / "results.html").read_text(encoding="utf-8")
    results = json.loads((output / "results.json").read_bytes())
    manifest = json.loads((output / "build-manifest.json").read_bytes())
    measured = next(row for row in results["results"] if row["status"] == "preview")
    assert measured["raw_url"] in html and measured["display"] in html
    assert pin.revision == results["results_commit"] == manifest["results_commit"]
    with pytest.raises(ValueError, match="differs from current declared inputs"):
        check_site(repository, Path("build/docs-site"))


def test_should_read_results_and_released_code_in_linked_worktree_when_path_is_stripped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: linked worktrees (.git file) for results and source plus local staged Git locators.
    git_bin = Path(selected_test_executable(_ROOT, "git")).resolve(strict=True)
    locator_payload = json.dumps(
        {
            "git_executable": git_bin.as_posix(),
            "schema": "kamerton.coverage-test-tools/v1",
        }
    )
    staged_root = tmp_path / "staged-checkout"
    shutil.copytree(_ROOT / "benchmarks", staged_root / "benchmarks")
    shutil.copytree(_ROOT / "spec", staged_root / "spec")
    (staged_root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    main_results = tmp_path / "results-main"
    main_results.mkdir()
    pin = commit_synthetic_forward_result(main_results)
    linked_results = tmp_path / "results-linked"
    _git(main_results, "worktree", "add", "--detach", str(linked_results), pin.revision)
    main_source = tmp_path / "source-main"
    main_source.mkdir()
    _git(main_source, "init", "--object-format=sha1", "-q")
    (main_source / "README.md").write_text("Linked worktree source\n", encoding="utf-8")
    _git(main_source, "add", "README.md")
    _git(main_source, "commit", "-qm", "init source")
    source_rev = _git(main_source, "rev-parse", "HEAD")
    linked_source = tmp_path / "source-linked"
    _git(main_source, "worktree", "add", "--detach", str(linked_source), source_rev)
    assert (main_results / ".git").is_dir() and (linked_results / ".git").is_file()
    assert (main_source / ".git").is_dir() and (linked_source / ".git").is_file()
    for tool_root in (staged_root, linked_source):
        locator = tool_root / "build/coverage/tmp/test-tools.json"
        locator.parent.mkdir(parents=True)
        locator.write_text(locator_payload, encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    # When: preview results and released code open the linked worktrees under an empty PATH.
    linked_pin = ResultsPin(linked_results, pin.revision)
    projected = read_preview_results(staged_root, linked_pin)
    released = _released_code(linked_source, source_rev)
    # Then: both linked worktrees resolve exact Git objects without ambient PATH tools.
    assert projected.revision == pin.revision
    assert any(row.status == "preview" for row in projected.rows)
    assert released is not None and released.revision == source_rev
    assert released.read_file("README.md") == b"Linked worktree source\n"
