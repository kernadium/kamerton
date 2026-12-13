"""The whole-snapshot duplicate check before the push (``--pre-push``).

Every copy in the whole-tree scan must match an approved permanent exception row. Recorded
debt excuses its copy only in the ordinary gate, so here it fails like an unrecorded copy.
Recorded text absent from the whole-tree scan also fails. The release run
(``make release-quality``) calls this mode through the registered duplication gate.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .duplication_reports import DUPLICATION_GUIDANCE, EXCEPTIONS_PATH
from .recorded_exceptions import (
    DEBT,
    EXCEPTION,
    matching_record,
    present_texts,
    record_index,
    recorded_row_lines,
    unmatched_records,
)


def pre_push_analysis(actual: Mapping[str, Any]) -> dict[str, Any]:
    """Every whole-tree copy must be an approved exception; recorded debt fails here."""
    records = record_index(actual.get("recorded_rows", ()))
    matched: list[dict[str, Any]] = []
    findings: list[str] = []
    for row in actual["entries"]:
        record = matching_record(row, records)
        kind = None if record is None else record["kind"]
        if record is not None:
            matched.append(
                {
                    **row,
                    "approved_packages": record["packages"],
                    "reason": record["reason"],
                    "kind": kind,
                }
            )
        if kind != EXCEPTION:
            state = "recorded debt, owed before the push" if kind == DEBT else "not recorded"
            findings.append(
                f"{row['language']} {row['fingerprint']}: {state}; sites={row['site_occurrences']}"
            )
    unmatched = unmatched_records(records, matched, present_texts(actual["entries"]))
    findings.extend(
        f"{record['language']} {record['text']}: recorded {record['kind']} matches no current copy"
        for record in unmatched
        if record["copies"] == "gone"
    )
    return {
        "findings": findings,
        "recorded_exceptions": [row for row in matched if row["kind"] == EXCEPTION],
        "recorded_debt": [row for row in matched if row["kind"] == DEBT],
        "unmatched_recorded_rows": unmatched,
    }


def emit_pre_push(actual: Mapping[str, Any], output: Path) -> int:
    """Write the whole-snapshot report; any copy that is not an approved exception fails."""
    summary = {
        "mode": "pre_push",
        "current": actual,
        **pre_push_analysis(actual),
        "guidance": DUPLICATION_GUIDANCE,
        "exceptions_record": EXCEPTIONS_PATH,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8"
    )
    counted = ("findings", "recorded_exceptions", "recorded_debt", "unmatched_recorded_rows")
    print(
        json.dumps(
            {
                "duplication_report": str(output),
                "mode": "pre_push",
                "scans": actual["scans"],
                "exceptions_record": EXCEPTIONS_PATH,
                "whole_tree_entries": len(actual["entries"]),
                **{key: len(summary[key]) for key in counted},
            },
            sort_keys=True,
        )
    )
    for line in recorded_row_lines(summary):
        print(line, file=sys.stderr)
    for finding in summary["findings"]:
        print("DUPLICATION_PRE_PUSH: " + finding, file=sys.stderr)
    if summary["findings"]:
        print("DUPLICATION_PRE_PUSH_GUIDANCE: " + DUPLICATION_GUIDANCE, file=sys.stderr)
    return int(bool(summary["findings"]))
