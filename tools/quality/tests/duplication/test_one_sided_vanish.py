"""Diagnostic one-sided vanish detection in merge-base duplication comparisons."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import duplication
from kamerton_quality.duplication_rules.duplication_comparison import (
    Hunks,
    comparison_analysis,
    current_intervals,
    emit_comparison,
)

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_FIRST = "src/rust/contracts/src/v1/update_provenance.rs"
_SECOND = "src/rust/cubecl/src/producer_bindings.rs"
_THIRD = "src/rust/burn/src/producer_bindings.rs"
_FP = "a" * 64
_OTHER_FP = "b" * 64
_THREE_OCCURRENCES = 3


def _entry(
    fingerprint: str,
    spans: tuple[tuple[str, int, int], ...],
    *,
    language: str = "rust",
    token_identities: dict[str, int] | None = None,
    token_copies: list[list[object]] | None = None,
) -> dict[str, Any]:
    site_spans = [{"path": path, "start": start, "end": end} for path, start, end in spans]
    row: dict[str, Any] = {
        "fingerprint": fingerprint,
        "language": language,
        "lines": max(end - start + 1 for _path, start, end in spans),
        "tokens": {"jscpd": 80},
        "occurrences": len(site_spans),
        "site_occurrences": dict(sorted(Counter(site["path"] for site in site_spans).items())),
        "site_spans": site_spans,
    }
    if token_identities is not None:
        row["token_identities"] = token_identities
    if token_copies is not None:
        row["token_copies"] = token_copies
    return row


def _analyze(
    actual_entries: list[dict[str, Any]],
    before_entries: list[dict[str, Any]],
    hunks: Hunks | None,
    changed_lines: dict[str, tuple[tuple[int, int], ...]] | None = None,
) -> dict[str, Any]:
    intervals = (
        changed_lines
        if changed_lines is not None
        else (current_intervals(hunks) if hunks is not None else {})
    )
    return comparison_analysis(
        {"entries": actual_entries, "scans": []},
        {"entries": before_entries, "scans": []},
        intervals,
        {},
        hunks,
    )


def test_should_report_one_sided_vanish_when_one_copy_changes_and_other_file_is_untouched() -> None:
    # Given: A base two-file clone that disappears after rewriting only the first file.
    base = _entry(_FP, ((_FIRST, 10, 25), (_SECOND, 254, 269)))
    hunks: Hunks = {_FIRST: ((10, 16, 10, 4),)}
    # When: Merge-base comparison analyses the vanished group.
    analysis = _analyze([], [base], hunks)
    # Then: The group is reported as a one-sided vanish without failing the comparison gate.
    assert analysis["findings"] == []
    assert analysis["one_sided_vanishes"] == [
        {
            "fingerprint": _FP,
            "language": "rust",
            "occurrences": 2,
            "site_occurrences": {_FIRST: 1, _SECOND: 1},
            "untouched_files": [_SECOND],
            "modified_files": [_FIRST],
            "untouched_sites": [{"path": _SECOND, "start": 254, "end": 269}],
            "touched_sites": [{"path": _FIRST, "start": 10, "end": 25}],
        }
    ]


def test_should_report_one_sided_vanish_when_second_file_only_changes_outside_clone_span() -> None:
    # Given: A vanished clone where the second file gained an unrelated import above its span.
    base = _entry(_FP, ((_FIRST, 10, 25), (_SECOND, 254, 269)))
    hunks: Hunks = {
        _FIRST: ((10, 16, 10, 4),),
        _SECOND: ((0, 0, 1, 1), (300, 2, 301, 2)),
    }
    # When: Merge-base comparison checks base-side hunks against each base span.
    analysis = _analyze([], [base], hunks)
    # Then: The verbatim untouched second span is still caught even though both files changed.
    assert analysis["findings"] == []
    assert len(analysis["one_sided_vanishes"]) == 1
    vanished = analysis["one_sided_vanishes"][0]
    assert vanished["untouched_files"] == []
    assert vanished["modified_files"] == [_FIRST, _SECOND]
    assert vanished["untouched_sites"] == [{"path": _SECOND, "start": 254, "end": 269}]
    assert vanished["touched_sites"] == [{"path": _FIRST, "start": 10, "end": 25}]


def test_should_report_one_sided_vanish_when_same_file_or_three_way_copies_partially_change() -> (
    None
):
    # Given: A same-file pair with only one span edited, and a three-way group with one survivor.
    same_file = _entry(_FP, ((_FIRST, 10, 20), (_FIRST, 60, 70)))
    three_way = _entry(_OTHER_FP, ((_FIRST, 100, 110), (_THIRD, 20, 30), (_SECOND, 40, 50)))
    hunks: Hunks = {
        _FIRST: ((10, 11, 10, 2), (100, 11, 91, 2)),
        _THIRD: ((20, 11, 20, 2),),
    }
    # When: Both groups disappear from the current scan.
    analysis = _analyze([], [three_way, same_file], hunks)
    # Then: Both are deterministically reported sorted by language and fingerprint.
    assert [row["fingerprint"] for row in analysis["one_sided_vanishes"]] == [_FP, _OTHER_FP]
    assert analysis["one_sided_vanishes"][0]["untouched_sites"] == [
        {"path": _FIRST, "start": 60, "end": 70}
    ]
    assert analysis["one_sided_vanishes"][1]["untouched_files"] == [_SECOND]
    assert analysis["one_sided_vanishes"][1]["modified_files"] == [_THIRD, _FIRST]
    assert analysis["one_sided_vanishes"][1]["occurrences"] == _THREE_OCCURRENCES


@pytest.mark.parametrize(
    ("hunks", "changed_lines"),
    (
        pytest.param(
            {_FIRST: ((10, 16, 10, 3),), _SECOND: ((254, 16, 254, 3),)},
            None,
            id="both-sides-edited",
        ),
        pytest.param(
            {_FIRST: ((10, 16, 10, 3),), _SECOND: ((254, 16, 253, 0),)},
            None,
            id="pure-deletion-on-second-side",
        ),
        pytest.param(
            {_FIRST: ((10, 16, 10, 3),), _SECOND: ((1, 300, 0, 0),)},
            None,
            id="second-file-deleted",
        ),
        pytest.param(
            {_FIRST: ((10, 16, 10, 3),), _SECOND: ((260, 0, 261, 2),)},
            None,
            id="pure-insertion-inside-second-span",
        ),
        pytest.param(
            None,
            {_FIRST: ((10, 25),), _SECOND: ((254, 269),)},
            id="changed-lines-fallback-both-files",
        ),
    ),
)
def test_should_not_report_vanish_when_every_base_copy_was_modified(
    hunks: Hunks | None,
    changed_lines: dict[str, tuple[tuple[int, int], ...]] | None,
) -> None:
    # Given: A base clone group where every base site was genuinely modified or deleted.
    base = _entry(_FP, ((_FIRST, 10, 25), (_SECOND, 254, 269)))
    # When: The group disappears after refactoring all copies.
    analysis = _analyze([], [base], hunks, changed_lines)
    # Then: No one-sided vanish is reported.
    assert analysis["findings"] == []
    assert analysis["one_sided_vanishes"] == []


@pytest.mark.parametrize(
    "mode",
    ("still-present", "mapped-rekey", "token-rekey", "untouched-tree"),
    ids=("still-present", "mapped-rekey", "token-rekey", "untouched-tree"),
)
def test_should_exclude_present_rekeyed_or_untouched_groups_when_detecting_vanishes(
    mode: str,
) -> None:
    # Given: A base group that either survives, re-keys at the same sites, re-keys by tokens, or
    # sits in an unmodified tree.
    token_id = "t" * 64
    base = _entry(
        _FP,
        ((_FIRST, 10, 25), (_SECOND, 254, 269)),
        token_identities={token_id: 2},
        token_copies=[[token_id, _FIRST, 10, 25, 0, 1], [token_id, _SECOND, 254, 269, 0, 1]],
    )
    hunks: Hunks = {_FIRST: ((12, 4, 12, 4),)}
    actual: list[dict[str, Any]]
    if mode == "still-present":
        actual = [base]
    elif mode == "mapped-rekey":
        actual = [_entry(_OTHER_FP, ((_FIRST, 10, 25), (_SECOND, 254, 269)))]
    elif mode == "token-rekey":
        hunks = {_FIRST: ((10, 16, 10, 17),)}
        actual = [
            _entry(
                _OTHER_FP,
                ((_FIRST, 10, 26), (_SECOND, 254, 269)),
                token_identities={token_id: 2},
                token_copies=[
                    [token_id, _FIRST, 10, 26, 0, 1],
                    [token_id, _SECOND, 254, 269, 0, 1],
                ],
            )
        ]
    else:
        actual = []
        hunks = {}
    # When: Merge-base comparison analyses the base and current groups.
    analysis = _analyze(actual, [base], hunks)
    # Then: None of these non-vanished or unmodified cases is reported as a one-sided vanish.
    assert analysis["one_sided_vanishes"] == []
    if mode in {"mapped-rekey", "token-rekey"}:
        assert len(analysis["mapped_same_site_rekeys"]) == 1


def test_should_emit_one_sided_vanish_from_real_git_hunks_when_comparison_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: A real Git repository where only one of two duplicated files changes between commits.
    git = str(fixture_executable("git"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(duplication, "selected_test_executable", lambda _root, _name: git)
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }

    def run_git(*args: str) -> str:
        done = subprocess.run(
            (git, *args), cwd=repo, env=env, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    run_git("init", "-q")
    body = "".join(f"line_{index} = {index}\n" for index in range(1, 15))
    for relative in ("tools/first.py", "tools/second.py"):
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    run_git("add", "tools/first.py", "tools/second.py")
    run_git("commit", "-q", "-m", "base")
    base_commit = run_git("rev-parse", "HEAD")
    (repo / "tools/first.py").write_text("def refactored():\n    return 1\n", encoding="utf-8")
    run_git("add", "tools/first.py")
    run_git("commit", "-q", "-m", "rewrite one side")
    # When: Real Git hunks drive comparison_analysis and emit_comparison.
    hunks = duplication.comparison_hunks(repo, base_commit)
    base_entry = _entry(
        _FP, (("tools/first.py", 1, 14), ("tools/second.py", 1, 14)), language="python"
    )
    analysis = comparison_analysis(
        {"entries": [], "scans": []},
        {"entries": [base_entry], "scans": []},
        current_intervals(hunks),
        {},
        hunks,
    )
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    status = emit_comparison(
        {"comparison_commit": base_commit, "current": {"scans": []}, **analysis},
        report_dir,
    )
    # Then: Exit status stays 0, stdout/summary JSON record the count and details, and stderr names
    # the untouched file and modified file.
    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)
    summary_payload = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert status == 0
    assert stdout_payload["one_sided_vanishes"] == 1
    assert summary_payload["one_sided_vanishes"][0]["untouched_files"] == ["tools/second.py"]
    assert summary_payload["one_sided_vanishes"][0]["modified_files"] == ["tools/first.py"]
    assert f"DUPLICATION_ONE_SIDED_VANISH: python {_FP}:" in captured.err
    assert "untouched_files=['tools/second.py']" in captured.err
    assert "untouched_sites=1/2" in captured.err


def test_should_fall_back_to_changed_lines_when_hunks_are_not_supplied() -> None:
    # Given: A comparison call without explicit diff hunks where only the first file changed.
    base = _entry(_FP, ((_FIRST, 10, 25), (_SECOND, 254, 269)))
    # When: comparison_analysis runs with hunks=None and changed_lines naming only _FIRST.
    analysis = _analyze([], [base], None, {_FIRST: ((10, 25),)})
    # Then: The untouched second file is still detected as a one-sided vanish.
    assert len(analysis["one_sided_vanishes"]) == 1
    assert analysis["one_sided_vanishes"][0]["untouched_files"] == [_SECOND]
    assert analysis["one_sided_vanishes"][0]["modified_files"] == [_FIRST]
