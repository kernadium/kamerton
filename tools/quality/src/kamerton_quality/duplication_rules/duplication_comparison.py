"""Existing detector scopes and runtime group evidence for merge-base comparison."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from operator import itemgetter
from pathlib import Path
from typing import Any

from .duplication_reports import (
    DUPLICATION_GUIDANCE,
    EXCEPTIONS_PATH,
    MIN_OCCURRENCES,
    changed_clone_growth,
    site_key,
)
from .recorded_exceptions import (
    DEBT,
    EXCEPTION,
    RecordIndex,
    matching_record,
    present_texts,
    record_index,
    recorded_row_lines,
    unmatched_records,
)

Hunks = Mapping[str, Sequence[tuple[int, ...]]]


def current_intervals(hunks: Hunks) -> dict[str, tuple[tuple[int, int], ...]]:
    return {
        path: tuple((first, first + count - 1) for _, _, first, count in rows if count)
        for path, rows in hunks.items()
        if any(row[3] for row in rows)
    }


def emit_comparison(summary: dict[str, Any], output: Path) -> int:
    (output / "summary.json").write_text(
        json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8"
    )
    vanishes = summary.get("one_sided_vanishes", ())
    print(
        json.dumps(
            {
                "duplication_report": str(output),
                "comparison_commit": summary["comparison_commit"],
                "scans": summary["current"]["scans"],
                "exceptions_record": EXCEPTIONS_PATH,
                "whole_tree_acceptance": "not_claimed",
                "previously_unscanned_cpd_groups": len(summary["previously_unscanned"]),
                "mapped_same_site_rekeys": len(summary["mapped_same_site_rekeys"]),
                "one_sided_vanishes": len(vanishes),
                "recorded_exceptions": len(summary["recorded_exceptions"]),
                "recorded_debt": len(summary["recorded_debt"]),
                "unmatched_recorded_rows": len(summary["unmatched_recorded_rows"]),
                "removable_processing_error_entries": summary["removable_processing_error_entries"],
            },
            sort_keys=True,
        )
    )
    for line in recorded_row_lines(summary):
        print(line, file=sys.stderr)
    for item in vanishes:
        print(
            f"DUPLICATION_ONE_SIDED_VANISH: {item['language']} {item['fingerprint']}: "
            f"untouched_files={item['untouched_files']}; "
            f"modified_files={item['modified_files']}; "
            f"untouched_sites={len(item['untouched_sites'])}/{item['occurrences']}",
            file=sys.stderr,
        )
    for finding in summary["findings"]:
        print("DUPLICATION_DELTA: " + finding, file=sys.stderr)
    if summary["previously_unscanned"]:
        print(
            "DUPLICATION_PREVIOUSLY_UNSCANNED: visibility changes and source-group proof are "
            "retained separately; unproved in-scope groups and jscpd growth fail. Report: "
            + str(output / "summary.json"),
            file=sys.stderr,
        )
    return int(bool(summary["findings"]))


def _mapped_line(line: int, hunks: Sequence[tuple[int, ...]]) -> tuple[int, int, bool] | None:
    offset = 0
    for old, old_count, current, count in hunks:
        if count and current <= line < current + count:
            return (old, old + old_count - 1, True) if old_count else None
        if line < current + (1 if count == 0 else 0):
            break
        offset += old_count - count
    return line + offset, line + offset, False


def _mapped_site(site: Mapping[str, Any], hunks: Hunks) -> dict[str, Any] | None:
    first = _mapped_line(site["start"], hunks.get(site["path"], ()))
    last = _mapped_line(site["end"], hunks.get(site["path"], ()))
    if first is None or last is None:
        return None
    mapped = {**site, "start": first[0], "end": last[1]}
    # Diff hunks do not prove columns inside rewritten endpoint lines. Whole-line
    # bounds deliberately refuse equal-boundary claims without that evidence.
    if first[2]:
        mapped.update(start_column=0, column_unit="unproved_diff_columns")
    if last[2]:
        mapped.update(end_column=0, column_unit="unproved_diff_columns")
    return mapped


def _same_site_group(
    current: Mapping[str, Any], base: Mapping[str, Any], mapped: Sequence[Mapping[str, Any]]
) -> bool:
    tokens, old_tokens = current.get("tokens", {}), base.get("tokens", {})
    if (
        current["language"] != base["language"]
        or set(current["site_occurrences"]) != set(base["site_occurrences"])
        or current["occurrences"] > base["occurrences"]
        or current.get("lines", 0) <= 0
        or current["lines"] > base.get("lines", 0)
        or not tokens
        or tokens.keys() != old_tokens.keys()
        or any(value <= 0 or value > old_tokens[name] for name, value in tokens.items())
    ):
        return False
    available = list(base["site_spans"])
    for site in mapped:
        candidates = [index for index, other in enumerate(available) if _span_covered(site, other)]
        if len(candidates) != 1:
            return False
        available.pop(candidates[0])
    return True


def mapped_rekeys(
    actual: Sequence[dict[str, Any]], before: Sequence[dict[str, Any]], hunks: Hunks | None
) -> list[dict[str, Any]]:
    """158(3)/11501: runtime one-group proof, never a stored allowance or body matcher."""
    if hunks is None:
        return []
    prior = {row["fingerprint"]: row for row in before}
    reserved = {row["fingerprint"] for row in actual}.intersection(prior)
    candidates: list[dict[str, Any]] = []
    for row in actual:
        if row["fingerprint"] in prior:
            continue
        mapped = [_mapped_site(site, hunks) for site in row["site_spans"]]
        if any(site is None for site in mapped):
            continue
        sites = [site for site in mapped if site is not None]
        matches = [base for base in before if _same_site_group(row, base, sites)]
        if len(matches) == 1 and matches[0]["fingerprint"] not in reserved:
            candidates.append({"current": row, "base": matches[0], "mapped_sites": sites})
    allocations = Counter(item["base"]["fingerprint"] for item in candidates)
    return [item for item in candidates if allocations[item["base"]["fingerprint"]] == 1]


def _copy_counts(rows: Sequence[dict[str, Any]]) -> Counter[str]:
    """How many distinct places in a tree hold each token sequence. Two detections (in one row or
    in two) that cover the same place, once extended over the comment blocks at their edges, are
    one copy."""
    places = {tuple(copy) for row in rows for copy in row.get("token_copies", ())}
    return Counter(str(place[0]) for place in places)


def token_rekeys(
    actual: Sequence[dict[str, Any]], before: Sequence[dict[str, Any]], proven: set[str]
) -> list[dict[str, Any]]:
    """Rows whose raw lines changed while their token sequences did not: a reformat, a rewrapped
    comment or a move.

    A row is re-keyed when every one of its sites' sequences has no more copies now than in the
    base tree. A site's sequence covers the whole comment block at each edge of its span; code
    tokens and literals count exactly, and comments word by word (token_identity). A copy is a
    distinct place holding a sequence, however many detections cover it. A new copy, or a copy
    that gained a token or changed a word, is a higher count or a different sequence, and still
    fails.
    """
    now, then = _copy_counts(actual), _copy_counts(before)
    prior = {row["fingerprint"] for row in before}
    return [
        {
            "current": row,
            "proof": "same_token_sequence",
            "token_identities": sorted(row["token_identities"]),
        }
        for row in actual
        if row["fingerprint"] not in prior
        and row["fingerprint"] not in proven
        and row.get("token_identities")
        and all(now[identity] <= then[identity] for identity in row["token_identities"])
    ]


def _growth(
    actual: Sequence[dict[str, Any]],
    before: Sequence[dict[str, Any]],
    changed_lines: Mapping[str, Sequence[tuple[int, int]]],
    hunks: Hunks | None,
    records: RecordIndex,
) -> tuple[tuple[str, ...], list[dict[str, Any]], list[dict[str, Any]]]:
    mapped = mapped_rekeys(actual, before, hunks)
    accepted = {item["current"]["fingerprint"] for item in mapped}
    mapped = [*mapped, *token_rekeys(actual, before, accepted)]
    accepted = {item["current"]["fingerprint"] for item in mapped}
    candidates = [row for row in actual if row["fingerprint"] not in accepted]
    excepted = [
        {
            **row,
            "approved_packages": record["packages"],
            "reason": record["reason"],
            "kind": record["kind"],
        }
        for row in candidates
        if (record := matching_record(row, records)) is not None
        and changed_clone_growth([row], before, changed_lines)
    ]
    excused = {row["fingerprint"] for row in excepted}
    failures = changed_clone_growth(
        [row for row in candidates if row["fingerprint"] not in excused], before, changed_lines
    )
    return failures, mapped, excepted


def _comparable_rows(
    rows: Sequence[dict[str, Any]], unscanned: set[tuple[object, ...]]
) -> tuple[dict[str, Any], ...]:
    comparable = []
    for row in rows:
        sites = [site for site in row["site_spans"] if site_key(site) not in unscanned]
        if sites:
            comparable.append(
                {
                    **row,
                    "site_spans": sites,
                    "occurrences": len(sites),
                    "site_occurrences": dict(
                        sorted(Counter(site["path"] for site in sites).items())
                    ),
                }
            )
    return tuple(comparable)


def _group_identity(group: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    # Runtime source-body identities and per-path multiplicity, never a stored allowance.
    return tuple(sorted((identity[0], identity[1]) for identity in group["body_identities"]))


def _span_covered(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if (
        left["path"] != right["path"]
        or left["start"] < right["start"]
        or left["end"] > right["end"]
    ):
        return False
    units_match = left.get("column_unit", "ascii") == right.get("column_unit", "ascii")
    if left["start"] == right["start"] and (
        not units_match or left.get("start_column", 0) < right.get("start_column", 0)
    ):
        return False
    return not (
        left["end"] == right["end"]
        and (not units_match or left.get("end_column", 0) > right.get("end_column", 0))
    )


def _covering_group(sites: Sequence[Mapping[str, Any]], group: Mapping[str, Any]) -> bool:
    other = group["sites"]
    if Counter(site["path"] for site in sites) != Counter(site["path"] for site in other):
        return False
    order = itemgetter("path", "start", "end")
    return all(
        _span_covered(left, right)
        for left, right in zip(sorted(sites, key=order), sorted(other, key=order), strict=True)
    )


def _base_group_proof(
    sites: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
    before: Sequence[Mapping[str, Any]],
    hunks: Hunks | None,
) -> Mapping[str, Any] | None:
    previous = {_group_identity(group): group for group in before}
    for group in actual:
        if _covering_group(sites, group) and _group_identity(group) in previous:
            return previous[_group_identity(group)]
    if hunks is not None:
        mappings = mapped_rekeys(
            [dict(group) for group in actual], [dict(group) for group in before], hunks
        )
        matches: list[Mapping[str, Any]] = [
            item["base"] for item in mappings if _covering_group(sites, item["current"])
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def _visibility_changes(
    language: str,
    paths: set[str],
    detectors: tuple[Mapping[str, Any], Mapping[str, Any]],
    exact_growth: Sequence[str],
    hunks: Hunks | None,
) -> tuple[list[dict[str, Any]], set[tuple[object, ...]], list[str]]:
    visible, failures = [], []
    actual, before = detectors
    unscanned: set[tuple[object, ...]] = set()
    for group in actual["cpd_groups"]:
        sites, production = group["sites"], group["production_sites"]
        if not any(site["path"] in paths for site in sites):
            continue
        unscanned.update(site_key(site) for site in sites)
        in_scope = len(production) >= MIN_OCCURRENCES
        proof = (
            _base_group_proof(production, actual["jscpd_groups"], before["jscpd_groups"], hunks)
            if in_scope
            else None
        )
        known = proof is not None and not exact_growth
        visible.append(
            {
                "language": language,
                "detector": "cpd",
                "visibility": "previously_unscanned",
                "classification": "known" if known else "new",
                "in_existing_gate_scope": in_scope,
                "newly_scanned_paths": sorted(paths),
                "sites": sites,
                "base_jscpd_group": proof,
                "current_jscpd_growth": bool(exact_growth),
            }
        )
        if in_scope and not known:
            failures.append(
                f"{language} CPD previously-unscanned group is new/unproved: "
                f"sites={production}. " + DUPLICATION_GUIDANCE
            )
    return visible, unscanned, failures


def _base_site_touched(site: Mapping[str, Any], hunks: Hunks) -> bool:
    """Whether any base-side diff hunk modifies, deletes or inserts inside a base clone span."""
    start, end = int(site["start"]), int(site["end"])
    for old_start, old_count, _new_start, _new_count in hunks.get(site["path"], ()):
        if old_count > 0:
            if max(start, old_start) <= min(end, old_start + old_count - 1):
                return True
        elif start <= old_start < end:
            return True
    return False


def _vanish_partition(
    sites: Sequence[Mapping[str, Any]],
    changed_lines: Mapping[str, Sequence[tuple[int, int]]],
    hunks: Hunks | None,
) -> tuple[list[str], list[str], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if hunks is None:
        touched = [site for site in sites if site["path"] in changed_lines]
        untouched = [site for site in sites if site["path"] not in changed_lines]
        modified_paths = {site["path"] for site in touched}
    else:
        touched = [site for site in sites if _base_site_touched(site, hunks)]
        untouched = [site for site in sites if not _base_site_touched(site, hunks)]
        modified_paths = {site["path"] for site in sites if hunks.get(site["path"])}
    all_paths = {site["path"] for site in sites}
    return (
        sorted(all_paths - modified_paths),
        sorted(all_paths & modified_paths),
        untouched,
        touched,
    )


def _rekeyed_base_markers(rekeys: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    fingerprints = {
        str(item["base"]["fingerprint"]) for item in rekeys if isinstance(item.get("base"), Mapping)
    }
    tokens = {
        str(identity)
        for item in rekeys
        if item.get("proof") == "same_token_sequence"
        for identity in item.get("token_identities", ())
    }
    return fingerprints, tokens


def one_sided_vanishes(
    actual: Sequence[Mapping[str, Any]],
    before: Sequence[Mapping[str, Any]],
    changed_lines: Mapping[str, Sequence[tuple[int, int]]],
    rekeys: Sequence[Mapping[str, Any]],
    hunks: Hunks | None = None,
) -> list[dict[str, Any]]:
    """Base clone groups absent from current while at least one base site stayed untouched.

    Diagnostic only: surfaces groups that disappeared because only one copy changed while another
    copy survived verbatim. Re-keyed groups and genuine multi-side refactors are excluded.
    """
    current_fingerprints = {row["fingerprint"] for row in actual}
    rekeyed_fingerprints, rekeyed_tokens = _rekeyed_base_markers(rekeys)
    vanishes: list[dict[str, Any]] = []
    for base in before:
        identity = base["fingerprint"]
        base_tokens = set(base.get("token_identities", ()))
        if (
            identity in current_fingerprints
            or identity in rekeyed_fingerprints
            or (base_tokens and base_tokens <= rekeyed_tokens)
        ):
            continue
        untouched_files, modified_files, untouched_sites, touched_sites = _vanish_partition(
            base["site_spans"], changed_lines, hunks
        )
        if untouched_sites and (touched_sites or modified_files):
            vanishes.append(
                {
                    "fingerprint": identity,
                    "language": base["language"],
                    "occurrences": base["occurrences"],
                    "site_occurrences": base["site_occurrences"],
                    "untouched_files": untouched_files,
                    "modified_files": modified_files,
                    "untouched_sites": list(untouched_sites),
                    "touched_sites": list(touched_sites),
                }
            )
    vanishes.sort(key=itemgetter("language", "fingerprint"))
    return vanishes


def _recorded(
    actual: Mapping[str, Any], records: RecordIndex, excepted: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Matched rows by kind, and the rows that matched nothing with their copies' presence."""
    detectors = actual.get("detectors", {}).values()
    present = present_texts(
        actual["entries"], *(detector.get("jscpd_production_entries", ()) for detector in detectors)
    )
    return {
        "recorded_exceptions": [row for row in excepted if row["kind"] == EXCEPTION],
        "recorded_debt": [row for row in excepted if row["kind"] == DEBT],
        "unmatched_recorded_rows": unmatched_records(records, excepted, present),
    }


def comparison_analysis(
    actual: Mapping[str, Any],
    before: Mapping[str, Any],
    changed_lines: Mapping[str, Sequence[tuple[int, int]]],
    known_errors: Mapping[str, frozenset[str]],
    hunks: Hunks | None = None,
) -> dict[str, Any]:
    """Preserve each detector's scope; visibility is known only with exact base-group proof.

    Growth that a row recorded in the current tree covers is reported apart from the findings:
    an approved exception, or debt that fails only the check before the push. Rows that covered
    no growth are listed with whether their copies remain. Base groups that disappeared while at
    least one base site remained untouched are reported in ``one_sided_vanishes``. None of these
    diagnostics fails here.
    """
    records = record_index(actual.get("recorded_rows", ()))
    previous = {
        row["language"]: set(row.get("cpd_processing_errors", ())) for row in before["scans"]
    }
    current = {
        row["language"]: set(row.get("cpd_processing_errors", ())) for row in actual["scans"]
    }
    visible: list[dict[str, Any]] = []
    unscanned: set[tuple[object, ...]] = set()
    findings: list[str] = []
    rekeys: list[dict[str, Any]] = []
    excepted: list[dict[str, Any]] = []
    for row in actual["scans"]:
        language = row["language"]
        paths = previous.get(language, set()).intersection(
            row.get("cpd_inapplicable_error_paths", ())
        )
        if not paths:
            continue
        now, prior = actual["detectors"][language], before["detectors"][language]
        exact_growth, exact_rekeys, exact_excepted = _growth(
            now["jscpd_production_entries"],
            prior["jscpd_production_entries"],
            changed_lines,
            hunks,
            records,
        )
        rekeys.extend({"detector": "jscpd", **item} for item in exact_rekeys)
        excepted.extend({"detector": "jscpd", **item} for item in exact_excepted)
        changes, sites, failures = _visibility_changes(
            language, paths, (now, prior), exact_growth, hunks
        )
        visible.extend(changes)
        unscanned.update(sites)
        findings.extend([*failures, *("jscpd exact: " + finding for finding in exact_growth)])
    growth, combined_rekeys, combined_excepted = _growth(
        _comparable_rows(actual["entries"], unscanned),
        before["entries"],
        changed_lines,
        hunks,
        records,
    )
    rekeys.extend({"detector": "combined", **item} for item in combined_rekeys)
    excepted.extend({"detector": "combined", **item} for item in combined_excepted)
    vanishes = one_sided_vanishes(
        actual["entries"], before["entries"], changed_lines, combined_rekeys, hunks
    )
    return {
        "findings": [*growth, *findings],
        "previously_unscanned": visible,
        "mapped_same_site_rekeys": rekeys,
        "one_sided_vanishes": vanishes,
        **_recorded(actual, records, excepted),
        "removable_processing_error_entries": {
            language: sorted(paths - previous.get(language, set()) - current.get(language, set()))
            for language, paths in known_errors.items()
        },
    }
