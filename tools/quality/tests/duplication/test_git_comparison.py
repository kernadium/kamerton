"""Duplication compares real merge-base source bytes and current changed lines only."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import duplication
from kamerton_quality.duplication_rules.duplication_comparison import (
    comparison_analysis,
    mapped_rekeys,
)
from kamerton_quality.duplication_rules.duplication_reports import EXCEPTIONS_PATH, DuplicationError

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_USAGE_EXIT = 2


def _git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(
        (str(fixture_executable()), "--no-optional-locks", "-C", str(root), *arguments),
        text=True,
        timeout=30,
    ).strip()


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def source_repository(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "-q", "-b", "current")
    stage_fixture_git(root)
    _git(root, "config", "user.name", "Duplication comparison fixture")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _write(root, "tools/first.py", "def calculate():\n    value = 1\n    return value\n")
    _write(root, "canonical-reference/removed.py", 'raise AssertionError("must never execute")\n')
    _write(root, "src/cpp/test/vendor/doctest/ignored.cpp", "int vendor;\n")
    _write(root, "docs/evidence/ignored.py", 'raise AssertionError("unowned evidence")\n')
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "actual common source")
    return root, _git(root, "rev-parse", "HEAD")


def test_should_materialize_only_merge_base_source_when_an_explicit_ref_is_compared(
    source_repository: tuple[Path, str], tmp_path: Path
) -> None:
    # Given: real divergent branches sharing one source-bearing commit.
    root, common = source_repository
    _git(root, "branch", "other")
    _write(root, "tools/first.py", "def current():\n    return 2\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "actual current branch")
    current = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "other")
    _write(root, "docs/other.md", "unrelated comparison branch\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "actual other branch")
    other = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "current")
    snapshot = tmp_path / "comparison"
    snapshot.mkdir()
    # When: the source-only snapshot resolves the explicit ref through native Git merge-base.
    commit, census = duplication.comparison_snapshot(root, snapshot, "other")
    # Then: neither branch tip nor historical executable code is substituted for the base.
    assert commit == common and commit not in {current, other}
    assert census["python"] == ("canonical-reference/removed.py", "tools/first.py")
    assert (snapshot / "tools/first.py").read_text() == (
        "def calculate():\n    value = 1\n    return value\n"
    )
    assert (
        (snapshot / "canonical-reference/removed.py").read_text().startswith("raise AssertionError")
    )
    assert not (snapshot / "docs").exists()
    assert not (snapshot / "src/cpp/test/vendor/doctest/ignored.cpp").exists()
    assert not (snapshot / ".git").exists()


@pytest.mark.parametrize(
    "reference", ("missing-ref", "blob", "tree", ""), ids=("missing", "blob", "tree", "empty")
)
def test_should_refuse_comparison_when_the_reference_is_unavailable_or_not_a_commit(
    source_repository: tuple[Path, str], tmp_path: Path, reference: str
) -> None:
    # Given: a real source repository and an unavailable or noncommit comparison target.
    root, _common = source_repository
    if reference == "blob":
        reference = _git(root, "rev-parse", "HEAD:tools/first.py")
    elif reference == "tree":
        reference = _git(root, "rev-parse", "HEAD^{tree}")
    snapshot = tmp_path / "comparison"
    snapshot.mkdir()
    # When: source snapshot preparation tries to resolve that explicit target.
    with pytest.raises(DuplicationError):
        duplication.comparison_snapshot(root, snapshot, reference)
    # Then: no partial historical source is passed to scanners.
    assert not any(snapshot.iterdir())


def test_should_derive_current_intervals_when_source_lines_are_added_modified_or_deleted(
    source_repository: tuple[Path, str],
) -> None:
    # Given: actual added, modified and deleted source against the retained common commit.
    root, common = source_repository
    _write(root, "tools/first.py", "def calculate():\n    value = 2\n    return value\n")
    _write(root, "src/python/added.py", "def added():\n    return 3\n")
    (root / "canonical-reference/removed.py").unlink()
    _git(root, "add", ".")
    # When: native Git computes the current zero-context changed intervals.
    intervals = duplication.changed_lines(root, common)
    # Then: deleted source has no invented current line interval.
    assert intervals["tools/first.py"] == ((2, 2),)
    assert intervals["src/python/added.py"] == ((1, 2),)
    assert not intervals.get("canonical-reference/removed.py")


@pytest.mark.parametrize(
    "unsupported", ("--baseline", "--write-baseline"), ids=("stored-baseline", "write-baseline")
)
def test_should_refuse_persistent_allowance_flags_when_the_duplication_cli_is_parsed(
    tmp_path: Path, unsupported: str
) -> None:
    # Given: valid current arguments plus one unsupported persistent-allowance option.
    argv = ["--repository-root", str(tmp_path), "--comparison-ref", "HEAD", unsupported]
    if unsupported == "--baseline":
        argv.append("old-allowance.json")
    # When: ordinary CLI admission parses the request, before any tool can execute.
    with pytest.raises(SystemExit) as refusal:
        duplication.main(argv)
    # Then: unsupported options retain the normal usage refusal.
    assert refusal.value.code == _USAGE_EXIT


def test_should_require_an_explicit_reference_when_the_duplication_cli_is_parsed(
    tmp_path: Path,
) -> None:
    # Given: no comparison source was selected for an otherwise isolated CLI request.
    # When: ordinary argument admission runs before scanner setup.
    with pytest.raises(SystemExit) as refusal:
        duplication.main(["--repository-root", str(tmp_path)])
    # Then: the gate cannot silently select HEAD or an accepted debt inventory.
    assert refusal.value.code == _USAGE_EXIT


def test_should_explain_failed_prerequisite_when_the_cli_cannot_compare_sources(
    source_repository: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a real repository and an explicit but unavailable comparison ref.
    root, _common = source_repository
    # When: ordinary admission fails before any scanner/tool can execute.
    status = duplication.main(
        ["--repository-root", str(root), "--comparison-ref", "missing-ref", "--min-tokens", "75"]
    )
    captured = capsys.readouterr()
    # Then: failure remains failure, with the cause, why, fix and existing review route visible.
    assert status == 1 and not captured.out
    assert "tracked-source discovery failed" in captured.err
    assert all(
        text in captured.err
        for text in (
            "Why:",
            "Fix:",
            "Exception route:",
            EXCEPTIONS_PATH,
            "error is not a clean scan",
        )
    )


def _clone_entry(paths: tuple[str, ...]) -> dict[str, object]:
    return {
        "fingerprint": "authored-same-body",
        "language": "cs",
        "occurrences": len(paths),
        "site_occurrences": dict.fromkeys(paths, 1),
        "site_spans": [{"path": path, "start": 1, "end": 3} for path in paths],
    }


def _exact_group(
    paths: tuple[str, ...], body: str = "authored-same-body", start: int = 1, end: int | None = None
) -> dict[str, object]:
    return {
        "sites": [
            {"path": path, "start": start, "end": start + 2 if end is None else end}
            for path in paths
        ],
        "body_identities": [(path, body) for path in paths],
    }


@pytest.mark.parametrize(
    "mode",
    (
        "known",
        "exact-growth",
        "missing-base",
        "different-body",
        "unrelated-range",
        "partial-overlap",
        "test-scope",
        "ordinary-growth",
        "inactive-entry",
    ),
    ids=(
        "known-only-with-exact-base-proof",
        "jscpd-growth-still-fails",
        "unheld-cpd-group-is-new",
        "same-paths-different-body-is-not-proof",
        "unrelated-copy-in-same-files-is-not-proof",
        "small-old-region-cannot-prove-larger-cpd-copy",
        "test-only-visibility-preserves-existing-scope",
        "ordinary-delta-still-fails",
        "removable-only-in-neither-tree",
    ),
)
def test_should_preserve_detector_provenance_when_a_prior_primary_blind_spot_closes(
    mode: str,
) -> None:
    # Given: authored detector groups with explicit body identities, coordinates and existing scope.
    path, other = "src/dotnet/PreviouslyRaw.cs", "src/dotnet/Other.cs"
    paths = (path, other)
    entry = _clone_entry(paths)
    transition = mode not in {"ordinary-growth", "inactive-entry"}
    entries = [] if mode in {"inactive-entry", "test-scope"} else [entry]
    exact = entries if mode != "missing-base" else []
    prior = exact if mode in {"known", "different-body", "unrelated-range"} else []
    current_group, prior_group = _exact_group(paths), _exact_group(paths)
    if mode == "different-body":
        prior = [{**entry, "fingerprint": "different-body"}]
        prior_group = _exact_group(paths, "different-body")
    elif mode in {"unrelated-range", "partial-overlap"}:
        if mode == "partial-overlap":
            entry = {
                **entry,
                "site_spans": [{"path": name, "start": 1, "end": 100} for name in paths],
            }
        current_group = prior_group = (
            _exact_group(paths, start=100)
            if mode == "unrelated-range"
            else _exact_group(paths, start=50, end=60)
        )
        exact = prior = [{**entry, "site_spans": current_group["sites"]}]
        entries = [{**entry, "fingerprint": "different-cpd-body"}, *exact]
    before = {
        "scans": [{"language": "cs", "cpd_processing_errors": [path] if transition else []}],
        "entries": prior,
        "detectors": {
            "cs": {
                "jscpd_production_entries": prior,
                "jscpd_groups": [prior_group] if prior else [],
            }
        },
    }
    actual = {
        "scans": [
            {"language": "cs", "cpd_processing_errors": [], "cpd_inapplicable_error_paths": [path]}
        ],
        "entries": entries,
        "detectors": {
            "cs": {
                "cpd_groups": [
                    {
                        "sites": entry["site_spans"],
                        "production_sites": [] if mode == "test-scope" else entry["site_spans"],
                    }
                ]
                if transition
                else [],
                "jscpd_production_entries": exact,
                "jscpd_groups": [current_group] if exact else [],
            }
        },
    }
    changes = {} if mode in {"different-body", "partial-overlap"} else {path: ((1, 3),)}
    # When: the existing detector scopes are compared without a file-name or visibility waiver.
    result = comparison_analysis(actual, before, changes, {"cs": frozenset({path})})
    # Then: every visibility change is disclosed; unproved in-scope groups or exact growth fail.
    assert bool(result["previously_unscanned"]) is transition
    assert bool(result["findings"]) is (mode not in {"known", "test-scope", "inactive-entry"})
    assert result["removable_processing_error_entries"]["cs"] == ([] if transition else [path])
    if transition:
        group = result["previously_unscanned"][0]
        assert group["visibility"] == "previously_unscanned" and group["detector"] == "cpd"
        assert group["classification"] == ("known" if mode == "known" else "new")
        assert group["in_existing_gate_scope"] is (mode != "test-scope")
        assert group["sites"] == entry["site_spans"]
    if mode == "exact-growth":
        assert any(finding.startswith("jscpd exact:") for finding in result["findings"])


def _rekey_group(name: str, start: int = 10, end: int = 20) -> dict[str, Any]:
    paths = ("tools/first.py", "tools/second.py")
    return {
        "fingerprint": name,
        "language": "python",
        "lines": end - start + 1,
        "tokens": {"jscpd": 80},
        "occurrences": 2,
        "site_occurrences": dict.fromkeys(paths, 1),
        "site_spans": [{"path": path, "start": start, "end": end} for path in paths],
    }


@pytest.mark.parametrize(
    "mode",
    (
        "rekey",
        "new",
        "lines",
        "tokens",
        "third",
        "partial",
        "ambiguous",
        "fragments",
        "reserved",
        "no-tokens",
        "no-diff",
    ),
    ids=(
        "same-site-rekey",
        "new-copy",
        "line-growth",
        "token-growth",
        "third-file-site",
        "one-line-overlap-not-proof",
        "two-base-groups",
        "shared-budget-not-spent-twice",
        "unchanged-group-reserves-base",
        "missing-token-proof",
        "missing-diff-proof",
    ),
)
def test_should_require_one_complete_base_mapping_when_runtime_groups_rekey(mode: str) -> None:
    # Given: two authored same-site groups, with one independently varied growth/proof defect.
    base, current = _rekey_group("base"), _rekey_group("current")
    previous, actual = [base], [current]
    if mode == "new":
        current = _rekey_group("current", 30, 40)
        actual = [current]
    elif mode in {"lines", "partial"}:
        current = _rekey_group("current", 1, 100)
        actual = [current]
        if mode == "partial":
            previous = [_rekey_group("base", 50, 60)]
    elif mode == "tokens":
        current["tokens"] = {"jscpd": 81}
    elif mode == "third":
        current["site_spans"] = [
            *current["site_spans"],
            {"path": "tools/third.py", "start": 10, "end": 20},
        ]
        current["site_occurrences"] = {**current["site_occurrences"], "tools/third.py": 1}
        current["occurrences"] = 3
    elif mode == "ambiguous":
        previous.append(_rekey_group("other-base", 9, 21))
    elif mode == "fragments":
        actual.append(_rekey_group("other-current", 11, 19))
    elif mode == "reserved":
        actual.append(base)
    elif mode == "no-tokens":
        current["tokens"] = {}
    hunks: dict[str, tuple[tuple[int, ...], ...]] | None = None if mode == "no-diff" else {}
    # When: runtime mapping proves full containment, file multiplicity and token/line limits.
    mappings = mapped_rekeys(actual, previous, hunks)
    result = comparison_analysis(
        {"entries": actual, "scans": []},
        {"entries": previous, "scans": []},
        {path: ((1, 100),) for row in actual for path in row["site_occurrences"]},
        {},
        hunks,
    )
    # Then: only the single proven rekey is separated; no new/grown/ambiguous group is waived.
    assert bool(mappings) is (mode == "rekey")
    assert bool(result["findings"]) is (mode != "rekey")
    assert [(item["base"], item["current"]) for item in mappings] == (
        [(base, current)] if mode == "rekey" else []
    )


def test_should_map_retained_prng_rekey_when_actual_scan_spans_shrink_through_diff() -> None:
    # Given: retained scan-7jrg1x6i's exact C# pair and its real zero-context Git hunks.
    paths = tuple(
        f"src/dotnet/Kamerton.{engine}.Tests/PrngSelftestExecutionTests.cs"
        for engine in ("Educational", "Optimized")
    )
    base, current = _rekey_group("retained-base"), _rekey_group("retained-current")
    for row, spans, tokens in (
        (base, ((17, 67), (9, 59)), 405),
        (current, ((16, 57), (7, 48)), 207),
    ):
        row.update(
            language="cs",
            tokens={"jscpd": tokens},
            lines=max(end - start + 1 for start, end in spans),
            site_occurrences=dict.fromkeys(paths, 1),
        )
        row["site_spans"] = [
            {"path": path, "start": start, "end": end, "start_column": column, "end_column": 5}
            for path, (start, end), column in zip(paths, spans, (30, 28), strict=True)
        ]
    hunks = {
        paths[0]: ((3, 1, 2, 0), (22, 10, 21, 2), (39, 1, 30, 1), (56, 1, 46, 0), (58, 1, 48, 1)),
        paths[1]: ((3, 2, 2, 0), (14, 10, 12, 2), (31, 1, 21, 1), (48, 1, 37, 0), (50, 1, 39, 1)),
    }
    # When: the already observed groups are compared without reading a baseline or rerunning tools.
    result = comparison_analysis(
        {"entries": [current], "scans": []},
        {"entries": [base], "scans": []},
        {paths[0]: ((21, 22),)},
        {},
        hunks,
    )
    # Then: the actual smaller group maps into one base group and is reported, not called growth.
    assert result["findings"] == []
    assert result["mapped_same_site_rekeys"][0]["base"] == base
    assert result["mapped_same_site_rekeys"][0]["mapped_sites"] == base["site_spans"]
