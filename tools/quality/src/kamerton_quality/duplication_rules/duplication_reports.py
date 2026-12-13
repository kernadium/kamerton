"""Strict current-tool reports and site-level multiplicity ratchet, never percentages."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from kamerton_build.strict_json import loads_unique_json

from .duplication_tools import PMD_VERSION
from .token_identity import (
    comment_only_lines,
    edge_extended_span,
    site_excerpt,
    token_identity,
)

MIN_TOKENS = 75
MIN_OCCURRENCES = 2
EXCEPTIONS_PATH = "tools/quality/duplication-exceptions.md"
DUPLICATION_GUIDANCE = (
    "Why: maintaining copies can hide a second implementation and lets fixes diverge. "
    "Fix: merge identical parts into the owning family package, retaining genuinely different "
    "approaches and verifying unchanged results; fix demonstrated scanner noise in the checker. "
    f"Exception route: record exact paths, symbols and reason in {EXCEPTIONS_PATH}, then obtain "
    "a recorded structural-copy disposition; listing debt never suppresses this failure."
)


class DuplicationError(ValueError):
    """A scanner, source boundary, Git comparison, or clone delta failed."""


@dataclass(frozen=True, order=True, slots=True)
class CloneSite:
    """Reported spans, not inferred physical copies: lines 1-based, columns 0-based.

    CPD character columns are shifted from 1-based; jscpd byte columns are already 0-based.
    ASCII endpoints share a unit; non-ASCII units and different endpoints remain distinct.
    """

    path: str
    start: int
    end: int
    start_column: int = 0
    end_column: int = 0
    column_unit: str = "ascii"
    token_counts: tuple[tuple[str, int], ...] = field(default=(), compare=False)


def _integer(value: object, role: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise DuplicationError(f"invalid {role}")
    return value


def _site(
    root: Path,
    value: object,
    start: tuple[object, object, str],
    end: tuple[object, object, str],
    expected: set[str],
) -> CloneSite:
    if not isinstance(value, str):
        raise DuplicationError("scanner source path is not text")
    path = Path(value)
    if not path.is_absolute():
        raise DuplicationError("scanner source path is not absolute")
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise DuplicationError("scanner source escapes repository") from error
    if relative not in expected or path.is_symlink() or path.resolve(strict=True) != path:
        raise DuplicationError("scanner source differs from selected census")
    first = _integer(start[0], "clone start")
    last = _integer(end[0], "clone end")
    first_column = _integer(start[1], "clone start column", minimum=0)
    last_column = _integer(end[1], "clone end column", minimum=0)
    lines = path.read_text(encoding="utf-8").splitlines()
    if last < first or last > len(lines):
        raise DuplicationError("scanner span escapes source")
    if (
        first_column > len(lines[first - 1].encode("utf-8"))
        or last_column > len(lines[last - 1].encode("utf-8"))
        or (first == last and last_column < first_column)
    ):
        raise DuplicationError("scanner columns escape source")
    unit = "ascii" if lines[first - 1].isascii() and lines[last - 1].isascii() else start[2]
    return CloneSite(relative, first, last, first_column, last_column, unit)


def cpd_groups(
    payload: bytes,
    root: Path,
    expected: set[str],
    aliases: Mapping[str, str] | None = None,
    approved_errors: frozenset[str] = frozenset(),
) -> tuple[frozenset[CloneSite], ...]:
    if b"<!DOCTYPE" in payload or b"<!ENTITY" in payload:
        raise DuplicationError("CPD report contains forbidden XML declarations")
    try:
        document = ElementTree.fromstring(payload)
    except ElementTree.ParseError as error:
        raise DuplicationError("CPD report is not XML") from error
    namespace = "{https://pmd-code.org/schema/cpd-report}"
    if document.tag != namespace + "pmd-cpd" or document.get("pmdVersion") != PMD_VERSION:
        raise DuplicationError("CPD report version differs")
    census: set[str] = set()
    errors: set[str] = set()
    groups: list[frozenset[CloneSite]] = []
    for record in document:
        if record.tag == namespace + "file":
            raw_path = record.get("path", "")
            path = Path((aliases or {}).get(raw_path, raw_path))
            try:
                relative = path.relative_to(root).as_posix()
                tokens = int(record.attrib["totalNumberOfTokens"])
            except (KeyError, ValueError) as error:
                raise DuplicationError("CPD file census is invalid") from error
            if relative not in expected or relative in census or tokens < 0:
                raise DuplicationError("CPD file census differs")
            census.add(relative)
        elif record.tag == namespace + "duplication":
            group = _cpd_group(record, namespace, root, expected, aliases or {})
            groups.append(group)
        elif record.tag == namespace + "error":
            _cpd_error(record, root, expected, errors)
        else:
            raise DuplicationError("CPD report contains an error or unknown record")
    _cpd_census(census, errors, expected, approved_errors)
    return tuple(groups)


def _cpd_census(
    census: set[str], errors: set[str], expected: set[str], approved_errors: frozenset[str]
) -> None:
    if errors != approved_errors:
        raise DuplicationError(
            f"CPD processing error set differs; added={sorted(errors - approved_errors)}, "
            f"missing={sorted(approved_errors - errors)}"
        )
    if census & errors or census | errors != expected:
        raise DuplicationError("CPD did not scan the complete selected source census")


def _cpd_error(
    record: ElementTree.Element, root: Path, expected: set[str], errors: set[str]
) -> None:
    if set(record.attrib) != {"filename", "msg"} or not record.get("msg", "").startswith(
        "LexException: Lexical error in file "
    ):
        raise DuplicationError("CPD report contains a non-lexical processing error")
    site = _site(root, record.get("filename"), (1, 0, "characters"), (1, 0, "characters"), expected)
    if Path(site.path).suffix == ".cs" and not _raw_string_error(
        record.attrib["msg"], root / site.path
    ):
        raise DuplicationError("CPD report contains a different C# processing error")
    if site.path in errors:
        raise DuplicationError("CPD report repeats a processing error")
    errors.add(site.path)


def applicable_processing_errors(
    root: Path, language: str, expected: set[str], known: frozenset[str]
) -> frozenset[str]:
    """The fixed named shortcoming applies only to that scanned tree's actual source form."""
    return frozenset(
        path
        for path in known.intersection(expected)
        if language != "cs" or '"""' in (root / path).read_text(encoding="utf-8")
    )


def _raw_string_error(message: str, path: Path) -> bool:
    pattern = (
        rf"LexException: Lexical error in file '{re.escape(str(path))}' at line "
        r"([1-9][0-9]*), column [1-9][0-9]*: token recognition error at: '\"\\n'"
    )
    match = re.fullmatch(pattern, message)
    lines = path.read_text(encoding="utf-8").splitlines()
    return match is not None and int(match[1]) <= len(lines) and '"""' in lines[int(match[1]) - 1]


def _cpd_group(
    record: ElementTree.Element,
    namespace: str,
    root: Path,
    expected: set[str],
    aliases: Mapping[str, str],
) -> frozenset[CloneSite]:
    try:
        if int(record.attrib["tokens"]) < MIN_TOKENS:
            raise DuplicationError("CPD reported a sub-threshold group")
        sites = frozenset(
            _site(
                root,
                aliases.get(child.attrib["path"], child.attrib["path"]),
                (int(child.attrib["line"]), int(child.get("column", "1")) - 1, "characters"),
                (int(child.attrib["endline"]), int(child.get("endcolumn", "1")) - 1, "characters"),
                expected,
            )
            for child in record
            if child.tag == namespace + "file"
        )
    except (KeyError, ValueError) as error:
        raise DuplicationError("CPD clone record is invalid") from error
    if len(sites) < MIN_OCCURRENCES:
        raise DuplicationError("CPD clone group has fewer than two distinct occurrences")
    return frozenset(
        replace(site, token_counts=(("cpd", int(record.attrib["tokens"])),)) for site in sites
    )


def jscpd_groups(
    payload: bytes,
    root: Path,
    expected: set[str],
    source_format: str,
) -> tuple[frozenset[CloneSite], ...]:
    document = loads_unique_json(payload.decode("utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("duplicates"), list):
        raise DuplicationError("jscpd report shape differs")
    statistics = document.get("statistics")
    if not isinstance(statistics, dict) or not isinstance(statistics.get("total"), dict):
        raise DuplicationError("jscpd source census is absent")
    sources = _integer(statistics["total"].get("sources"), "jscpd eligible sources", minimum=0)
    if sources > len(expected):
        raise DuplicationError("jscpd eligible source count exceeds selected census")
    formats = statistics.get("formats")
    if not isinstance(formats, dict) or set(formats) != ({source_format} if sources else set()):
        raise DuplicationError("jscpd source formats differ")
    groups: list[frozenset[CloneSite]] = []
    for record in document["duplicates"]:
        if not isinstance(record, dict) or record.get("format") != source_format:
            raise DuplicationError("jscpd clone format differs")
        if (
            record.get("kind") != "exact"
            or _integer(record.get("tokens"), "jscpd tokens") < MIN_TOKENS
        ):
            raise DuplicationError("jscpd emitted a non-exact or sub-threshold clone")
        sites = frozenset(
            _jscpd_site(record.get(name), root, expected) for name in ("firstFile", "secondFile")
        )
        if len(sites) != MIN_OCCURRENCES:
            raise DuplicationError("jscpd clone has fewer than two distinct occurrences")
        groups.append(
            frozenset(replace(site, token_counts=(("jscpd", record["tokens"]),)) for site in sites)
        )
    return tuple(groups)


def scanner_token_counts(
    groups: Sequence[frozenset[CloneSite]],
) -> dict[CloneSite, dict[str, int]]:
    counts: dict[CloneSite, dict[str, int]] = {}
    for group in groups:
        for site in group:
            row = counts.setdefault(site, {})
            for detector, tokens in site.token_counts:
                row[detector] = max(row.get(detector, 0), tokens)
    return counts


def _site_document(site: CloneSite) -> dict[str, Any]:
    return {key: value for key, value in asdict(site).items() if key != "token_counts"}


def _jscpd_site(value: object, root: Path, expected: set[str]) -> CloneSite:
    if not isinstance(value, dict):
        raise DuplicationError("jscpd clone site is absent")
    start, end = value.get("startLoc"), value.get("endLoc")
    if not isinstance(start, dict) or not isinstance(end, dict):
        raise DuplicationError("jscpd clone location is absent")
    return _site(
        root,
        value.get("name"),
        (start.get("line"), start.get("column", 0), "utf8_bytes"),
        (end.get("line"), end.get("column", 0), "utf8_bytes"),
        expected,
    )


def union_groups(groups: Sequence[frozenset[CloneSite]]) -> tuple[frozenset[CloneSite], ...]:
    """Union reports by actual occurrence, preserving N-way and same-file copies."""
    merged: list[set[CloneSite]] = []
    for group in groups:
        connected = set(group)
        separate: list[set[CloneSite]] = []
        for previous in merged:
            if connected.intersection(previous):
                connected.update(previous)
            else:
                separate.append(previous)
        # A later join can connect an earlier separate component.
        while any(connected.intersection(previous) for previous in separate):
            remaining = []
            for previous in separate:
                if connected.intersection(previous):
                    connected.update(previous)
                else:
                    remaining.append(previous)
            separate = remaining
        merged = [*separate, connected]
    return tuple(sorted((frozenset(group) for group in merged), key=sorted))


def fingerprint(root: Path, language: str, site: CloneSite) -> str:
    lines = (root / site.path).read_text(encoding="utf-8").splitlines()[site.start - 1 : site.end]
    body = "\n".join(lines)
    if not body:
        raise DuplicationError("clone fingerprint has no source")
    # Keep languages separate even when their literal source text happens to coincide.
    return hashlib.sha256((language + "\n" + body).encode("utf-8")).hexdigest()


def occurrence_entries(
    root: Path,
    language: str,
    groups: Sequence[frozenset[CloneSite]],
    token_counts: Mapping[CloneSite, Mapping[str, int]] | None = None,
) -> tuple[dict[str, Any], ...]:
    sites = set().union(*groups) if groups else set()
    grouped: dict[str, list[CloneSite]] = {}
    for site in sorted(sites):
        grouped.setdefault(fingerprint(root, language, site), []).append(site)
    return tuple(
        {
            "fingerprint": digest,
            "language": language,
            "lines": max(site.end - site.start + 1 for site in members),
            "tokens": {
                detector: max((token_counts or {})[site][detector] for site in members)
                for detector in set.intersection(
                    *(set((token_counts or {}).get(site, {})) for site in members)
                )
            },
            "occurrences": len(members),
            "site_occurrences": dict(sorted(Counter(site.path for site in members).items())),
            "site_spans": [_site_document(site) for site in members],
            **_token_record(root, language, members),
        }
        for digest, members in sorted(grouped.items())
    )


def _token_record(root: Path, language: str, sites: Sequence[CloneSite]) -> dict[str, Any]:
    """The row's token identities (how many of its distinct copies have each) and the copies."""
    copies = _token_copies(root, language, sites)
    return {
        "token_identities": dict(sorted(Counter(copy[0] for copy in copies).items())),
        "token_copies": [list(copy) for copy in copies],
    }


def _token_copies(
    root: Path, language: str, sites: Sequence[CloneSite]
) -> list[tuple[str, str, int, int, int, int]]:
    """Each site's token identity and the place it covers, each site extended over the whole
    comment block at its edges. Two detections that then cover the same place are one copy."""
    copies: set[tuple[str, str, int, int, int, int]] = set()
    for site in sites:
        text = (root / site.path).read_text(encoding="utf-8")
        lines = text.splitlines()
        span = edge_extended_span(
            comment_only_lines(language, text),
            lines,
            (site.start, site.end, site.start_column, site.end_column),
            site.column_unit,
        )
        start, end, first_column, last_column = span
        excerpt = site_excerpt(lines, start, end, (first_column, last_column), site.column_unit)
        copies.add((token_identity(language, excerpt), site.path, *span))
    return sorted(copies)


def changed_clone_growth(
    actual: Sequence[dict[str, Any]],
    before: Sequence[dict[str, Any]],
    changed_lines: Mapping[str, Sequence[tuple[int, int]]],
) -> tuple[str, ...]:
    """Reject increased runtime group multiplicity touching current changed lines.

    This is a development delta, not acceptance of untouched whole-tree debt.
    Same-site rekeys require the separate runtime diff/group proof before this
    strict multiplicity check; absent proof a changed fingerprint still fires.
    """
    prior = {row["fingerprint"]: row["occurrences"] for row in before}
    failures = []
    for row in actual:
        allowed = prior.get(row["fingerprint"], 0)
        touched = any(
            max(site["start"], first) <= min(site["end"], last)
            for site in row["site_spans"]
            for first, last in changed_lines.get(site["path"], ())
        )
        if row["occurrences"] > allowed and touched:
            failures.append(
                f"{row['language']} {row['fingerprint']}: occurrences {row['occurrences']} > "
                f"{allowed}; delta={row['occurrences'] - allowed}; "
                f"sites={row['site_occurrences']}. " + DUPLICATION_GUIDANCE
            )
    return tuple(failures)


def detector_provenance(
    root: Path,
    language: str,
    primary: Sequence[frozenset[CloneSite]],
    secondary: Sequence[frozenset[CloneSite]],
    production: Sequence[frozenset[CloneSite]],
) -> dict[str, Any]:
    """Reuse the already-classified production sites, without another boundary/scanner pass."""
    sites = set().union(*production) if production else set()
    exact = tuple(group & sites for group in secondary if len(group & sites) >= MIN_OCCURRENCES)
    token_counts = scanner_token_counts((*primary, *secondary))
    exact_tokens = {
        site: {"jscpd": counts["jscpd"]}
        for site, counts in (token_counts or {}).items()
        if "jscpd" in counts
    }
    entries = occurrence_entries(root, language, exact, exact_tokens)
    identities = {
        site_key(site): row["fingerprint"] for row in entries for site in row["site_spans"]
    }
    return {
        "cpd_groups": [
            {
                "sites": [_site_document(site) for site in sorted(group)],
                "production_sites": [asdict(site) for site in sorted(group & sites)],
            }
            for group in primary
        ],
        "jscpd_groups": [
            {
                **_group_entry(root, language, group, exact_tokens),
                "sites": [_site_document(site) for site in sorted(group)],
                "body_identities": sorted(
                    (site.path, identities[site_key(_site_document(site))]) for site in group
                ),
            }
            for group in exact
        ],
        "jscpd_production_entries": entries,
    }


def _group_entry(
    root: Path,
    language: str,
    group: frozenset[CloneSite],
    tokens: Mapping[CloneSite, Mapping[str, int]],
) -> dict[str, Any]:
    rows = occurrence_entries(root, language, (group,), tokens)
    identities = sorted(row["fingerprint"] for row in rows)
    return {
        "fingerprint": hashlib.sha256("\n".join(identities).encode()).hexdigest(),
        "language": language,
        "lines": max(site.end - site.start + 1 for site in group),
        "tokens": {"jscpd": max(tokens[site]["jscpd"] for site in group)} if tokens else {},
        "occurrences": len(group),
        "site_occurrences": dict(Counter(site.path for site in group)),
        "site_spans": [_site_document(site) for site in sorted(group)],
    }


def retain_clone_groups(
    groups: Sequence[frozenset[CloneSite]], hidden: AbstractSet[CloneSite]
) -> tuple[frozenset[CloneSite], ...]:
    """Drop hidden sites from every group and keep only groups of two or more."""
    retained = (group - hidden for group in groups)
    return tuple(group for group in retained if len(group) >= MIN_OCCURRENCES)


def site_key(site: Mapping[str, Any]) -> tuple[object, ...]:
    return tuple(
        site.get(key, 0)
        for key in ("path", "start", "end", "start_column", "end_column", "column_unit")
    )
