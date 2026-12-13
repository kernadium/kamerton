"""Recorded duplicate rows, matched on duplicated text and packages: exceptions and debt.

Each row of the record's two tables names a language, the identity of the duplicated text and
the package of every copy it covers. The text identity is the finding's fingerprint: the
SHA-256 of the language and the duplicated source lines, never of a path. A finding matches a
row when it has the same text and no package holds more of its copies than the row names.
Moving files within their packages therefore keeps the match, while a copy in another
package, an extra copy, or edited text is reported again.

An approved permanent exception excuses its finding everywhere. A debt row excuses its finding
in the ordinary gate and fails the whole-snapshot check before the push. A row that matched
nothing is listed for review, marked by whether its copies are still in the whole-tree scan;
only a row whose copies are gone is stale. The listing never fails the gate.

A package is the unit directly under its source root: ``canonical-reference``,
``tests/conformance``, ``tools/<tool>`` or ``src/<language>/<package>``, which is each
language's own package (a Python distribution, .NET project, Rust crate, C++ component,
Julia package or Mojo package).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .duplication_reports import EXCEPTIONS_PATH, DuplicationError

SECTION = "## Recorded permanent exceptions"
DEBT_SECTION = "## Recorded duplication debt"
EXCEPTION = "exception"
DEBT = "debt"
_KINDS = ((SECTION, EXCEPTION), (DEBT_SECTION, DEBT))
TABLE_COLUMNS = ("Language", "Duplicated text", "Packages", "Reason")
# Each source root, and how many folders below it name a package.
PACKAGE_LEVELS = (
    ("canonical-reference", 0),
    ("tests/conformance", 0),
    ("tools", 1),
    ("src", 2),
)
_TEXT = re.compile(r"`([0-9a-f]{64})`")
_PACKAGE = re.compile(r"`([^`\s,]+)`")
_DIVIDER = re.compile(r":?-{3,}:?")
_HEADER_ROWS = 2

RecordIndex = Mapping[tuple[str, str], Mapping[str, Any]]


def package_of(path: str) -> str:
    """The package that holds a repository path."""
    for root, levels in PACKAGE_LEVELS:
        if path.startswith(root + "/"):
            parts = path.split("/")
            return "/".join(parts[: min(root.count("/") + 1 + levels, len(parts) - 1)])
    raise DuplicationError(f"path is outside every source root: {path}")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]


def _row(line: str, languages: Collection[str], kind: str) -> dict[str, Any]:
    cells = _cells(line)
    if len(cells) != len(TABLE_COLUMNS):
        raise DuplicationError(f"recorded {kind} row needs four cells: {line}")
    language, text, packages, reason = cells
    identity = _TEXT.fullmatch(text)
    copies = [_PACKAGE.fullmatch(part.strip()) for part in packages.split(",")]
    if language not in languages or identity is None or not reason or None in copies:
        raise DuplicationError(f"recorded {kind} row is malformed: {line}")
    names = sorted(match.group(1) for match in copies if match is not None)
    if any(package_of(name + "/source") != name for name in names):
        raise DuplicationError(f"recorded {kind} names a folder that is not a package: {line}")
    return {
        "language": language,
        "text": identity.group(1),
        "packages": names,
        "reason": reason,
        "kind": kind,
    }


def _table(lines: Sequence[str], heading: str) -> Sequence[str]:
    """The rows of one section, which must hold exactly one contiguous table."""
    indices = [index for index, line in enumerate(lines) if line.lstrip().startswith("|")]
    if not indices or indices != list(range(indices[0], indices[0] + len(indices))):
        raise DuplicationError(f"{EXCEPTIONS_PATH}: '{heading}' needs one contiguous table")
    table = [lines[index] for index in indices]
    if (
        len(table) < _HEADER_ROWS
        or tuple(_cells(table[0])) != TABLE_COLUMNS
        or len(_cells(table[1])) != len(TABLE_COLUMNS)
        or not all(_DIVIDER.fullmatch(cell) for cell in _cells(table[1]))
    ):
        raise DuplicationError(f"{EXCEPTIONS_PATH}: the '{heading}' table header differs")
    return table[_HEADER_ROWS:]


def _section_rows(
    lines: Sequence[str], heading: str, kind: str, languages: Collection[str]
) -> list[dict[str, Any]]:
    if heading not in lines:
        return []
    section = lines[lines.index(heading) + 1 :]
    ending = next(
        (index for index, line in enumerate(section) if line.startswith("## ")), len(section)
    )
    return [_row(line, languages, kind) for line in _table(section[:ending], heading)]


def read_recorded_rows(root: Path, languages: Collection[str]) -> list[dict[str, Any]]:
    """The recorded exception and debt rows; a missing record or section records none."""
    path = root / EXCEPTIONS_PATH
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [
        row for heading, kind in _KINDS for row in _section_rows(lines, heading, kind, languages)
    ]
    if len(record_index(records)) != len(records):
        raise DuplicationError(f"{EXCEPTIONS_PATH}: a duplicated text is recorded twice")
    return records


def record_index(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], Any]:
    """Recorded rows by language and duplicated-text identity."""
    return {(record["language"], record["text"]): record for record in records}


def matching_record(row: Mapping[str, Any], records: RecordIndex) -> Mapping[str, Any] | None:
    """The recorded row that covers a finding's text and every one of its copies."""
    record = records.get((row["language"], row["fingerprint"]))
    if record is None:
        return None
    allowed: Counter[str] = Counter(record["packages"])
    copies = Counter(package_of(site["path"]) for site in row["site_spans"])
    return record if all(count <= allowed[name] for name, count in copies.items()) else None


def present_texts(*entry_lists: Iterable[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """The language and duplicated-text identities of the whole-tree scan's entries."""
    return {(row["language"], row["fingerprint"]) for rows in entry_lists for row in rows}


def unmatched_records(
    records: RecordIndex,
    matched: Iterable[Mapping[str, Any]],
    present: Collection[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Rows that matched nothing, marked by whether their copies are still in the whole tree."""
    used = {(row["language"], row["fingerprint"]) for row in matched}
    return [
        {**records[key], "copies": "present" if key in present else "gone"}
        for key in sorted(records)
        if key not in used
    ]


def recorded_row_lines(summary: Mapping[str, Any]) -> list[str]:
    """One stderr line per matched or unmatched recorded row of a gate summary."""
    lines = [
        f"DUPLICATION_RECORDED_{row['kind'].upper()}: {row['language']} {row['fingerprint']}: "
        f"sites={row['site_occurrences']}; reason={row['reason']}"
        for row in (*summary["recorded_exceptions"], *summary["recorded_debt"])
    ]
    lines.extend(
        f"DUPLICATION_UNMATCHED_{record['kind'].upper()}: {record['language']} "
        f"{record['text']}: packages={record['packages']}; matched no finding, "
        f"copies {record['copies']}"
        for record in summary["unmatched_recorded_rows"]
    )
    return lines
