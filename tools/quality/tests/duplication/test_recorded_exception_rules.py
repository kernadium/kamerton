"""Recorded exception and debt rows name a text identity and packages, never file paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import duplication
from kamerton_quality.duplication_rules.duplication_comparison import (
    comparison_analysis,
    emit_comparison,
)
from kamerton_quality.duplication_rules.duplication_reports import EXCEPTIONS_PATH, DuplicationError
from kamerton_quality.duplication_rules.pre_push import emit_pre_push, pre_push_analysis
from kamerton_quality.duplication_rules.recorded_exceptions import (
    DEBT_SECTION,
    PACKAGE_LEVELS,
    SECTION,
    matching_record,
    package_of,
    read_recorded_rows,
    record_index,
)

_TEXT = "a" * 64
_TABLE = "| Language | Duplicated text | Packages | Reason |\n| --- | --- | --- | --- |\n"
_ROW = f"| cpp | `{_TEXT}` | `src/cpp/kokkos`, `src/cpp/hip` | each engine names its routes |\n"


def _record(root: Path, text: str) -> None:
    path = root / EXCEPTIONS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("path", "package"),
    (
        ("src/cpp/hip/source/runner/selftest/common.cpp", "src/cpp/hip"),
        ("src/python/jax/src/kamerton_jax/optimizer/step.py", "src/python/jax"),
        ("src/mojo/kamerton_mojo/runner/forward/preparation.mojo", "src/mojo/kamerton_mojo"),
        ("tools/quality/src/kamerton_quality/duplication.py", "tools/quality"),
        ("tests/conformance/bootstrap/test_cases.py", "tests/conformance"),
        ("canonical-reference/src/kamerton_canonical/runner.py", "canonical-reference"),
    ),
    ids=(
        "cpp-component",
        "python-distribution",
        "mojo-package",
        "tool",
        "conformance",
        "reference",
    ),
)
def test_should_name_owning_package_when_a_path_moves_below_it(path: str, package: str) -> None:
    # Given: A path inside a package and the same file moved one folder deeper.
    moved = f"{package}/topic/" + path.removeprefix(package + "/")
    # When: Both paths are mapped to their packages.
    packages = (package_of(path), package_of(moved))
    # Then: Both resolve to the same unit directly under the source root.
    assert packages == (package, package)


def test_should_cover_every_scanned_root_when_packages_are_resolved() -> None:
    # Given: The roots the duplicate check scans.
    roots = set(duplication.OWNED_ROOTS)
    # When: The package rule's roots are listed.
    covered = {root for root, _levels in PACKAGE_LEVELS}
    # Then: No scanned root lacks a package rule, and nothing else has one.
    assert covered == roots
    with pytest.raises(DuplicationError, match="outside every source root"):
        package_of("unowned-documentation/record.md")


def test_should_read_rows_when_the_table_is_padded_by_a_formatter(tmp_path: Path) -> None:
    # Given: A recorded row in a table whose columns a formatter padded.
    padded = "|  Language | Duplicated text  |  Packages | Reason |\n| :--- | --- | ---: | --- |\n"
    _record(tmp_path, f"# Debt\n\n{SECTION}\n\nRows follow.\n\n{padded}{_ROW}\n## Later\n| x |\n")
    # When: The recorded exceptions are read.
    records = read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)
    # Then: The row keeps its text identity and one package entry per approved copy.
    assert records == [
        {
            "language": "cpp",
            "text": _TEXT,
            "packages": ["src/cpp/hip", "src/cpp/kokkos"],
            "reason": "each engine names its routes",
            "kind": "exception",
        }
    ]


@pytest.mark.parametrize(
    "row",
    (
        _ROW.replace("| cpp |", "| fortran |"),
        _ROW.replace(_TEXT, _TEXT[:12]),
        _ROW.replace(f"`{_TEXT}`", _TEXT),
        _ROW.replace("`src/cpp/hip`", "`src/cpp/hip/source`"),
        _ROW.replace("`src/cpp/hip`", "`docs/hip`"),
        _ROW.replace("each engine names its routes", ""),
        _ROW.replace(" | each engine names its routes", ""),
        _ROW + _ROW,
    ),
    ids=(
        "unknown-language",
        "short-identity",
        "identity-without-backticks",
        "folder-below-package",
        "outside-source-roots",
        "empty-reason",
        "three-cells",
        "listed-twice",
    ),
)
def test_should_refuse_record_when_a_row_is_malformed(tmp_path: Path, row: str) -> None:
    # Given: A recorded exception row that does not state an exact text, packages and reason.
    _record(tmp_path, f"{SECTION}\n\n{_TABLE}{row}")
    # When: The recorded exceptions are read.
    with pytest.raises(DuplicationError):
        # Then: The record is refused instead of matching more or less than it states.
        read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)


@pytest.mark.parametrize(
    "text",
    (f"{SECTION}\n\nNo table.\n", f"{SECTION}\n\n{_TABLE}{_ROW}\nprose\n{_ROW}"),
    ids=("no-table", "split-table"),
)
def test_should_refuse_section_when_its_table_is_missing_or_split(
    tmp_path: Path, text: str
) -> None:
    # Given: A section without exactly one contiguous exception table.
    _record(tmp_path, text)
    # When: The recorded exceptions are read.
    with pytest.raises(DuplicationError):
        # Then: A broken section is an error, never a silently shorter list.
        read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)


def test_should_record_nothing_when_the_section_or_record_is_absent(tmp_path: Path) -> None:
    # Given: No record, then a record without the exceptions section.
    absent = read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)
    _record(tmp_path, "# Debt\n\nAction lists only.\n")
    # When: The recorded exceptions are read from the record without the section.
    without_section = read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)
    # Then: Nothing is excepted, so every finding still fails.
    assert absent == without_section == []


@pytest.mark.parametrize(
    ("paths", "matches"),
    (
        (("src/cpp/hip/a.cpp", "src/cpp/kokkos/b.cpp"), True),
        (("src/cpp/hip/moved/a.cpp", "src/cpp/kokkos/deeper/moved/b.cpp"), True),
        (("src/cpp/hip/a.cpp",), True),
        (("src/cpp/hip/a.cpp", "src/cpp/kokkos/b.cpp", "src/cpp/runner/c.cpp"), False),
        (("src/cpp/hip/a.cpp", "src/cpp/hip/c.cpp", "src/cpp/kokkos/b.cpp"), False),
    ),
    ids=("recorded", "moved", "one-copy-left", "new-package", "extra-copy"),
)
def test_should_match_finding_when_its_copies_stay_in_recorded_packages(
    paths: tuple[str, ...], matches: bool
) -> None:
    # Given: A recorded exception for one copy in each of two packages.
    index = record_index(
        [{"language": "cpp", "text": _TEXT, "packages": ["src/cpp/hip", "src/cpp/kokkos"]}]
    )
    row = {
        "language": "cpp",
        "fingerprint": _TEXT,
        "site_spans": [{"path": path} for path in paths],
    }
    # When: A finding with that text is matched against the record.
    record = matching_record(row, index)
    # Then: Moves within the packages match; a copy into a new place or an extra copy does not.
    assert (record is not None) is matches
    assert matching_record({**row, "fingerprint": "b" * 64}, index) is None


_PATHS = ("src/cpp/hip/a.cpp", "src/cpp/kokkos/b.cpp")
_OTHER = "b" * 64


def _copy(text: str) -> dict[str, Any]:
    """A copy of one text, once in each of the two packages."""
    return {
        "fingerprint": text,
        "language": "cpp",
        "occurrences": len(_PATHS),
        "site_occurrences": dict.fromkeys(_PATHS, 1),
        "site_spans": [{"path": path, "start": 1, "end": 9} for path in _PATHS],
    }


def _recorded(text: str, kind: str) -> dict[str, Any]:
    return {
        "language": "cpp",
        "text": text,
        "packages": ["src/cpp/hip", "src/cpp/kokkos"],
        "reason": f"{kind} reason",
        "kind": kind,
    }


def _compare(
    current: list[dict[str, Any]], rows: list[dict[str, Any]], base: list[dict[str, Any]]
) -> dict[str, Any]:
    """The ordinary comparison, with every copy's lines changed since the base."""
    actual = {"entries": current, "scans": [], "recorded_rows": rows}
    changed = dict.fromkeys(_PATHS, ((1, 9),))
    return comparison_analysis(actual, {"entries": base, "scans": []}, changed, {})


def test_should_list_recorded_row_without_failing_when_it_excuses_no_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: A growing copy, the row that records it, and a row whose copies are gone.
    rows = [_recorded(_OTHER, "exception"), _recorded(_TEXT, "exception")]
    # When: The comparison is analysed and its report is written.
    analysis = _compare([_copy(_TEXT)], rows, [])
    status = emit_comparison(
        {"comparison_commit": "c" * 40, "current": {"scans": []}, **analysis}, tmp_path
    )
    # Then: Only the row that matched nothing is listed, and the listing leaves the gate passing.
    assert [row["fingerprint"] for row in analysis["recorded_exceptions"]] == [_TEXT]
    assert analysis["unmatched_recorded_rows"] == [{**rows[0], "copies": "gone"}]
    assert (analysis["findings"], status) == ([], 0)
    errors = capsys.readouterr().err
    assert f"DUPLICATION_UNMATCHED_EXCEPTION: cpp {_OTHER}: " in errors
    assert "matched no finding, copies gone" in errors


def test_should_mark_unmatched_rows_by_their_copies_when_nothing_grows() -> None:
    # Given: An exception whose copies are unchanged since the base, and debt whose copies are gone.
    rows = [_recorded(_TEXT, "exception"), _recorded(_OTHER, "debt")]
    # When: The comparison finds no growth.
    analysis = _compare([_copy(_TEXT)], rows, [_copy(_TEXT)])
    # Then: Both rows are listed; only the debt row, whose copies are gone, is stale.
    assert analysis["findings"] == []
    assert analysis["unmatched_recorded_rows"] == [
        {**rows[0], "copies": "present"},
        {**rows[1], "copies": "gone"},
    ]


def test_should_fail_recorded_debt_only_when_the_snapshot_is_checked_before_the_push() -> None:
    # Given: A growing copy recorded as debt.
    rows = [_recorded(_TEXT, "debt")]
    # When: The ordinary comparison and the check before the push read the same tree.
    ordinary = _compare([_copy(_TEXT)], rows, [])
    before_push = pre_push_analysis({"entries": [_copy(_TEXT)], "recorded_rows": rows})
    # Then: The ordinary gate excuses the debt; the check before the push fails on it.
    assert ordinary["findings"] == []
    assert [row["fingerprint"] for row in ordinary["recorded_debt"]] == [_TEXT]
    assert [finding.split()[1] for finding in before_push["findings"]] == [_TEXT + ":"]
    assert "recorded debt, owed before the push" in before_push["findings"][0]
    assert before_push["recorded_exceptions"] == []


@pytest.mark.parametrize(
    "kind", ["exception", "debt"], ids=["removed-exception-fails", "removed-debt-fails"]
)
def test_should_fail_before_push_when_recorded_text_has_no_current_copy(
    tmp_path: Path, kind: str
) -> None:
    # Given: one approved copy survives; a second recorded text has disappeared.
    snapshot = {
        "entries": [_copy(_TEXT)],
        "recorded_rows": [_recorded(_TEXT, "exception")],
        "scans": [],
    }
    assert emit_pre_push(snapshot, tmp_path) == 0
    snapshot["recorded_rows"].append(_recorded(_OTHER, kind))
    # When: check the same tree with the stale record still in the table.
    status = emit_pre_push(snapshot, tmp_path)
    # Then: a clean copy census cannot hide the obsolete fingerprint.
    assert status == 1
    assert any(_OTHER in finding for finding in pre_push_analysis(snapshot)["findings"])


def test_should_fail_new_copy_when_other_copies_are_recorded_as_debt() -> None:
    # Given: A growing copy recorded as debt and a new growing copy of other text.
    rows = [_recorded(_TEXT, "debt")]
    # When: The ordinary comparison reads both.
    analysis = _compare([_copy(_TEXT), _copy(_OTHER)], rows, [])
    # Then: Only the new copy fails; the debt is reported apart.
    assert [finding.split()[1] for finding in analysis["findings"]] == [_OTHER + ":"]
    assert [row["fingerprint"] for row in analysis["recorded_debt"]] == [_TEXT]


def test_should_read_debt_rows_when_the_record_has_a_debt_table(tmp_path: Path) -> None:
    # Given: One exception table and one debt table.
    debt = _ROW.replace(_TEXT, _OTHER)
    _record(tmp_path, f"{SECTION}\n\n{_TABLE}{_ROW}\n{DEBT_SECTION}\n\n{_TABLE}{debt}")
    # When: The recorded rows are read.
    rows = read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)
    # Then: Each row keeps its table's kind.
    assert [(row["text"], row["kind"]) for row in rows] == [(_TEXT, "exception"), (_OTHER, "debt")]


def test_should_refuse_record_when_one_text_is_both_exception_and_debt(tmp_path: Path) -> None:
    # Given: The same duplicated text in the exception table and the debt table.
    _record(tmp_path, f"{SECTION}\n\n{_TABLE}{_ROW}\n{DEBT_SECTION}\n\n{_TABLE}{_ROW}")
    # When: The recorded rows are read.
    with pytest.raises(DuplicationError, match="recorded twice"):
        # Then: The record is refused instead of letting one kind win.
        read_recorded_rows(tmp_path, duplication.LANGUAGE_EXTENSIONS)
