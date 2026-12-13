"""Verified earlier-public-source-revision acceptance, ancestry, linking, and CLI checks."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_quality.docs_site.__main__ import main as docs_site_main
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.git_source import released_sources
from kamerton_quality.docs_site.results.reproduction import reproduction

from tools.quality.tests.docs_site.results.test_preview_results import (
    _single_ranked_route_root,
)
from tools.quality.tests.docs_site.results_test_support import (
    ROOT,
    put_run_durations,
)
from tools.quality.tests.docs_site.results_test_support import (
    base_document as _document,
)
from tools.quality.tests.docs_site.results_test_support import (
    fill_did_not_run_rows as _fill_did_not_run_rows,
)
from tools.quality.tests.docs_site.results_test_support import (
    git as _git,
)
from tools.quality.tests.docs_site.results_test_support import (
    pin_checkout as _pin,
)
from tools.quality.tests.docs_site.results_test_support import (
    put_result as _put,
)
from tools.quality.tests.docs_site.results_test_support import (
    release_run_context as _release_run_context,
)
from tools.quality.tests.docs_site.results_test_support import (
    stage_cli_docs_release_fixture as _stage_cli_docs_release_fixture,
)
from tools.quality.tests.docs_site.results_test_support import (
    write_probe_evidence as _write_probe_evidence,
)

_CLI_USAGE_EXIT = 2


def _stage_linear_source_history(
    checkout: Path,
) -> tuple[Path, tuple[str, str], tuple[str, str], tuple[str, str]]:
    root = _single_ranked_route_root(checkout)
    readme = root / "src/cpp/hip/README.md"
    readme.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "src/cpp/hip/README.md", readme)
    oldest = _pin(root).revision
    oldest_tree = _git(root, "rev-parse", f"{oldest}^{{tree}}")
    readme.write_text("C++ HIP earlier public commit\n", encoding="utf-8")
    earlier = _pin(root).revision
    earlier_tree = _git(root, "rev-parse", f"{earlier}^{{tree}}")
    readme.write_text("C++ HIP pinned public commit\n", encoding="utf-8")
    pinned = _pin(root).revision
    pinned_tree = _git(root, "rev-parse", f"{pinned}^{{tree}}")
    trees = (oldest_tree, earlier_tree, pinned_tree)
    assert len(set(trees)) == len(trees)
    return root, (oldest, oldest_tree), (earlier, earlier_tree), (pinned, pinned_tree)


def _measured_forward_row(
    profile_id: str,
    template_id: str,
    revision: str,
    tree: str,
) -> JsonObject:
    row = _document()
    row["profile_id"] = profile_id
    context = _release_run_context(revision, tree)
    require_object(context["command"], "command")["template_id"] = template_id
    row["run_context"] = context
    return row


def test_should_link_pinned_and_earlier_ancestor_commits_and_refuse_third_when_release_checked(
    checkout: Path,
) -> None:
    # Given: a release roster mixing one row on pinned, one on its verified earlier ancestor,
    # and negative controls on an unverified ancestor, a mismatched tree, and a third branch commit.
    root, (oldest, oldest_tree), (earlier, earlier_tree), (pinned, pinned_tree) = (
        _stage_linear_source_history(checkout)
    )
    _git(root, "checkout", "-qb", "side-branch", oldest)
    (root / "src/cpp/hip/README.md").write_text("Side branch commit\n", encoding="utf-8")
    unrelated = _pin(root).revision
    unrelated_tree = _git(root, "rev-parse", f"{unrelated}^{{tree}}")
    _git(root, "checkout", "-q", pinned)
    b1 = "diagnostic_network_2_batch1_existing_2a_streams"
    b16384 = "diagnostic_network_2_batch16384_existing_2a_streams"
    t1 = "preview_forward_network2_batch1_v1"
    t16384 = "preview_forward_network2_batch16384_v1"
    _put(checkout, canonical_json_bytes(_measured_forward_row(b1, t1, pinned, pinned_tree)))
    earlier_file = _put(
        checkout, canonical_json_bytes(_measured_forward_row(b16384, t16384, earlier, earlier_tree))
    )
    _fill_did_not_run_rows(
        root,
        checkout,
        skip=frozenset({("cpp-hip-forward-session", b1), ("cpp-hip-forward-session", b16384)}),
    )
    put_run_durations(checkout, ("cpp-hip",), source_commit=pinned)
    mixed = _pin(checkout)
    # When: release results are read with both pinned and earlier commits, without earlier, and
    # with unverified/mismatched/unrelated row revisions.
    pin_with_earlier = ResultsPin(
        checkout, mixed.revision, pinned, earlier_public_source_revision=earlier
    )
    projected = read_preview_results(root, pin_with_earlier, requirement="release")
    # Then: pinned and verified earlier rows each link to their own commit and satisfy release.
    pinned_url = f"https://github.com/kernadium/kamerton/tree/{pinned}/src/cpp/hip"
    earlier_url = f"https://github.com/kernadium/kamerton/tree/{earlier}/src/cpp/hip"
    assert projected.metadata_complete is True
    assert projected.record()["release_metadata_complete"] is True
    by_profile = {
        row.identity.profile_id: row
        for row in projected.rows
        if row.identity.plan_id == "cpp-hip-forward-session"
    }
    assert by_profile[b1].reproduction.source_url == pinned_url
    assert by_profile[b16384].reproduction.source_url == earlier_url
    for rendered in (projected.markdown(), projected.markdown(repository_front_page=True)):
        assert pinned_url in rendered and earlier_url in rendered
    with pytest.raises(ValueError, match="lack reviewed release reproduction metadata"):
        read_preview_results(
            root, ResultsPin(checkout, mixed.revision, pinned), requirement="release"
        )
    for bad_rev, bad_tree in (
        (oldest, oldest_tree),
        (unrelated, unrelated_tree),
        (earlier, pinned_tree),
        (pinned, earlier_tree),
    ):
        earlier_file.unlink()
        earlier_file = _put(
            checkout, canonical_json_bytes(_measured_forward_row(b16384, t16384, bad_rev, bad_tree))
        )
        bad_pin = ResultsPin(
            checkout, _pin(checkout).revision, pinned, earlier_public_source_revision=earlier
        )
        partial = read_preview_results(root, bad_pin)
        bad_row = next(
            row
            for row in partial.rows
            if row.identity.plan_id == "cpp-hip-forward-session"
            and row.identity.profile_id == b16384
        )
        assert bad_row.reproduction.source_url is None
        assert partial.metadata_complete is False
        with pytest.raises(ValueError, match="lack reviewed release reproduction metadata"):
            read_preview_results(root, bad_pin, requirement="release")


def _stage_two_scope_history(
    checkout: Path,
) -> tuple[str, str, str, str, str]:
    (checkout / "spec").mkdir()
    for scope in ("src/old", "src/new"):
        folder = checkout / scope
        folder.mkdir(parents=True)
        (folder / "README.md").write_text(f"{scope}\n", encoding="utf-8")

    def write_registry(scope: str) -> None:
        (checkout / "spec/engines.json").write_text(
            json.dumps(
                {
                    "engines": [
                        {
                            "engine_id": "cpp_hip",
                            "documentation": {"reproduction": f"{scope}/README.md"},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    write_registry("src/old")
    earlier = _pin(checkout).revision
    earlier_tree = _git(checkout, "rev-parse", f"{earlier}^{{tree}}")
    third_same_tree = _pin(checkout).revision
    assert _git(checkout, "rev-parse", f"{third_same_tree}^{{tree}}") == earlier_tree
    write_registry("src/new")
    pinned = _pin(checkout).revision
    pinned_tree = _git(checkout, "rev-parse", f"{pinned}^{{tree}}")
    assert pinned_tree != earlier_tree
    return earlier, earlier_tree, third_same_tree, pinned, pinned_tree


def _context_document(rev: str, tree: str | None) -> JsonObject:
    document = _document()
    document["run_context"] = {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "recorded", "value": rev},
        "source_tree": (
            {"status": "recorded", "value": tree}
            if tree is not None
            else {"status": "not_recorded", "value": None}
        ),
        "machine": {"status": "recorded", "class": "workstation", "power_mode": "balanced"},
        "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
        "known_defects": {"status": "reviewed", "ids": []},
    }
    return document


def test_should_link_each_row_to_its_own_commit_and_refuse_mismatches_when_earlier_source_matches(
    checkout: Path,
) -> None:
    # Given: distinct ancestor scopes, an empty same-tree descendant, and a third commit sharing
    # the earlier tree.
    earlier, earlier_tree, third_same_tree, pinned, pinned_tree = _stage_two_scope_history(checkout)
    pinned_code, earlier_code = released_sources(checkout, pinned, earlier)
    assert pinned_code is not None and earlier_code is not None
    # When: reproduction checks pinned, earlier, mismatched-tree, missing-tree, and third commits.
    cases = (
        (pinned, pinned_tree, True, f"https://github.com/kernadium/kamerton/tree/{pinned}/src/new"),
        (
            earlier,
            earlier_tree,
            True,
            f"https://github.com/kernadium/kamerton/tree/{earlier}/src/old",
        ),
        (earlier, pinned_tree, False, None),
        (earlier, None, False, None),
        (pinned, earlier_tree, False, None),
        (third_same_tree, earlier_tree, False, None),
    )
    for rev, tree, expect_match, expect_url in cases:
        rendered = reproduction(
            _context_document(rev, tree),
            route="cpp-hip",
            released_code=pinned_code,
            earlier_released_code=earlier_code,
        )
        # Then: each accepted commit resolves its own commit and scope; mismatches stay unlinked.
        assert rendered.source_matches_pin is expect_match
        assert rendered.source_url == expect_url
        assert rendered.complete is (expect_url is not None)
    same_tree_pinned, same_tree_earlier = released_sources(checkout, third_same_tree, earlier)
    earlier_row = _context_document(earlier, earlier_tree)
    same_tree_result = reproduction(
        earlier_row,
        route="cpp-hip",
        released_code=same_tree_pinned,
        earlier_released_code=same_tree_earlier,
    )
    assert same_tree_result.source_url == (
        f"https://github.com/kernadium/kamerton/tree/{earlier}/src/old"
    )
    with pytest.raises(ValueError, match="requires a pinned public source commit"):
        reproduction(
            earlier_row, route="cpp-hip", released_code=None, earlier_released_code=earlier_code
        )


def test_should_refuse_non_ancestor_missing_or_malformed_earlier_source_when_pin_validated(
    checkout: Path,
) -> None:
    # Given: a source repo with linear history, a diverged sibling branch, and a newer descendant.
    root, (oldest, _), (earlier, earlier_tree), (pinned, _) = _stage_linear_source_history(checkout)
    (root / "src/cpp/hip/README.md").write_text("Descendant commit\n", encoding="utf-8")
    newer = _pin(root).revision
    _git(root, "checkout", "-qb", "diverged", oldest)
    (root / "src/cpp/hip/README.md").write_text("Diverged sibling\n", encoding="utf-8")
    sibling = _pin(root).revision
    _git(root, "checkout", "-q", pinned)
    empty_results = _pin(checkout)
    # When: ResultsPin and preview reading validate malformed, duplicate, missing, or non-ancestor
    # earlier revisions.
    # Then: every invalid earlier revision fails closed with a clear diagnostic.
    with pytest.raises(ValueError, match="requires a public source revision"):
        ResultsPin(checkout, empty_results.revision, earlier_public_source_revision=earlier)
    with pytest.raises(ValueError, match="full lowercase Git commit ID"):
        ResultsPin(checkout, empty_results.revision, pinned, earlier_public_source_revision="HEAD")
    with pytest.raises(ValueError, match="must differ from public source revision"):
        ResultsPin(checkout, empty_results.revision, pinned, earlier_public_source_revision=pinned)
    with pytest.raises(ValueError, match="requires a public source revision"):
        released_sources(root, None, earlier)
    with pytest.raises(ValueError, match="must be a strict ancestor"):
        released_sources(root, pinned, pinned)
    for bad_earlier, pattern in (
        (sibling, "not an ancestor of the pinned public source commit"),
        (newer, "not an ancestor of the pinned public source commit"),
        ("e" * 40, "earlier public source commit is unavailable"),
        (earlier_tree, "earlier public source commit is unavailable"),
    ):
        with pytest.raises(ValueError, match=pattern):
            read_preview_results(
                root,
                ResultsPin(
                    checkout,
                    empty_results.revision,
                    pinned,
                    earlier_public_source_revision=bad_earlier,
                ),
            )


@pytest.mark.parametrize(
    ("extra_argv", "expected_err"),
    [
        pytest.param(
            ["--earlier-public-source-revision", "a" * 40],
            "--earlier-public-source-revision requires a pinned results checkout",
            id="missing-results-root",
        ),
        pytest.param(
            [
                "--results-root",
                "results",
                "--results-revision",
                "b" * 40,
                "--earlier-public-source-revision",
                "a" * 40,
            ],
            "--earlier-public-source-revision requires --public-source-revision",
            id="missing-public-source-revision",
        ),
    ],
)
def test_should_refuse_earlier_source_flag_without_prerequisites_when_cli_parses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_argv: list[str],
    expected_err: str,
) -> None:
    # Given: a docs_site CLI invocation supplying --earlier-public-source-revision without its
    # required results pin or --public-source-revision.
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "build", *extra_argv])
    # When: argparse validates the CLI options.
    # Then: argparse exits with usage error code 2 and the prerequisite diagnostic.
    with pytest.raises(SystemExit) as caught:
        docs_site_main()
    assert caught.value.code == _CLI_USAGE_EXIT
    assert expected_err in capsys.readouterr().err


def _stage_mixed_commit_cli_fixture(
    tmp_path: Path, checkout: Path
) -> tuple[Path, ResultsPin, ResultsPin, ResultsPin]:
    docs_root, _initial_data, earlier_source = _stage_cli_docs_release_fixture(tmp_path, checkout)
    (docs_root / "src/python/jax/RELEASE_NOTE.txt").write_text("pinned commit\n", encoding="utf-8")
    pinned_source = _pin(docs_root)
    pinned_tree = _git(docs_root, "rev-parse", f"{pinned_source.revision}^{{tree}}")
    b16384 = "diagnostic_network_2_batch16384_existing_2a_streams"
    jax_route: JsonObject | None = None
    for existing in (checkout / "results").glob("*.json"):
        payload = json.loads(existing.read_bytes())
        route = require_object(payload["route"], "route")
        if payload["profile_id"] == b16384 and route["plan_id"] == "python-jax-gpu-forward-session":
            jax_route = dict(route)
            existing.unlink()
            break
    assert jax_route is not None
    pinned_row = _document()
    pinned_row["profile_id"] = b16384
    pinned_row["route"] = jax_route
    run_context = _release_run_context(pinned_source.revision, pinned_tree)
    require_object(run_context["command"], "command")["template_id"] = (
        "preview_forward_network2_batch16384_v1"
    )
    runtime = require_object(run_context["runtime"], "runtime")
    runtime["id"] = "python_jax"
    runtime["mode"] = "compiled"
    pinned_row["run_context"] = run_context
    _put(checkout, canonical_json_bytes(pinned_row))
    mixed_pinned = _pin(checkout)
    hw_evidence = _write_probe_evidence(
        tmp_path / "mixed-probe-evidence.json", commit=mixed_pinned.revision
    )
    mixed_data = ResultsPin(checkout, mixed_pinned.revision, hardware_limits_path=hw_evidence)
    return docs_root, mixed_data, earlier_source, pinned_source


def _assert_manifest_only_earlier_revision_drift(
    docs_root: Path,
    checkout: Path,
    pinned_rev: str,
    earlier_rev: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for existing in (checkout / "results").glob("*.json"):
        existing.unlink()
    empty_data = _pin(checkout)
    empty_args = [
        "--repository-root",
        str(docs_root),
        "--output",
        "build/docs-site-empty",
        "--results-root",
        str(checkout),
        "--results-revision",
        empty_data.revision,
        "--public-source-revision",
        pinned_rev,
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kamerton_quality.docs_site",
            "build",
            *empty_args,
            "--earlier-public-source-revision",
            earlier_rev,
        ],
    )
    docs_site_main()
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "check", *empty_args])
    with pytest.raises(ValueError, match=r"first differing file build-manifest\.json"):
        docs_site_main()


def test_should_bind_earlier_source_in_manifest_and_links_when_docs_site_cli_runs(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a release docs fixture whose batch-1 row ran on an earlier ancestor commit and whose
    # batch-16384 row runs on the pinned commit.
    docs_root, mixed_data, earlier_source, pinned_source = _stage_mixed_commit_cli_fixture(
        tmp_path, checkout
    )
    assert mixed_data.hardware_limits_path is not None
    common_args = [
        "--repository-root",
        str(docs_root),
        "--output",
        "build/docs-site",
        "--results-root",
        str(checkout),
        "--results-revision",
        mixed_data.revision,
        "--public-source-revision",
        pinned_source.revision,
        "--earlier-public-source-revision",
        earlier_source.revision,
        "--results-hardware-limits",
        str(mixed_data.hardware_limits_path),
        "--require-release-metadata",
    ]
    # When: build, check, and results-readme run with both revisions and check runs after drift.
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "build", *common_args])
    docs_site_main()
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "check", *common_args])
    docs_site_main()
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "results-readme", *common_args])
    capsys.readouterr()
    docs_site_main()
    readme_stdout = capsys.readouterr().out
    # Then: both commits link to themselves, manifest binds both revisions, and drift fails check.
    manifest = json.loads((docs_root / "build/docs-site/build-manifest.json").read_bytes())
    results_html = (docs_root / "build/docs-site/results.html").read_text(encoding="utf-8")
    earlier_url = (
        f"https://github.com/kernadium/kamerton/tree/{earlier_source.revision}/src/python/jax"
    )
    pinned_url = (
        f"https://github.com/kernadium/kamerton/tree/{pinned_source.revision}/src/python/jax"
    )
    assert manifest["public_source_revision"] == pinned_source.revision
    assert manifest["earlier_public_source_revision"] == earlier_source.revision
    assert earlier_url in results_html and pinned_url in results_html
    assert earlier_url in readme_stdout and pinned_url in readme_stdout
    drifted_args = [
        arg
        for arg in common_args
        if arg
        not in {
            "--earlier-public-source-revision",
            earlier_source.revision,
            "--require-release-metadata",
        }
    ]
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "check", *drifted_args])
    with pytest.raises(ValueError, match="differs from current declared inputs"):
        docs_site_main()
    _assert_manifest_only_earlier_revision_drift(
        docs_root, checkout, pinned_source.revision, earlier_source.revision, monkeypatch
    )
