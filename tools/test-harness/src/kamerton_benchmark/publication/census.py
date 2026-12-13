"""Complete-or-absent wrong-answer census using the canonical comparison owners."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from importlib import import_module
from pathlib import Path
from typing import cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from ..runtime.benchmark_source_tree import BenchmarkSourceError, verified_input_tree

_OUTCOMES = frozenset({"rejected", "accepted", "no_evidence"})


def census_record(rows: Iterable[JsonObject], binding: JsonObject) -> JsonObject:
    """Only return totals after the iterator completes; an interruption emits nothing."""
    retained: list[JsonValue] = []
    bound_only: JsonObject = {}
    seen: set[str] = set()
    totals: JsonObject = dict.fromkeys(sorted(_OUTCOMES), 0)
    for supplied in rows:
        row = dict(supplied)
        analytic = row.pop("bound_only_comparisons", None)
        if analytic is not None:
            bound_only[str(row.get("asset_sha256"))] = analytic
        identity, outcome = row.get("comparison_id"), row.get("outcome")
        if (
            not isinstance(identity, str)
            or not identity
            or identity in seen
            or not isinstance(outcome, str)
            or outcome not in _OUTCOMES
        ):
            raise BenchmarkError(
                "BENCH_CENSUS_ROW", "comparison identity/outcome is invalid or duplicated"
            )
        seen.add(identity)
        retained.append(row)
        totals[outcome] = int(str(totals[outcome])) + 1
    if not retained:
        raise BenchmarkError("BENCH_CENSUS_EMPTY", "an empty census is not a passing census")
    return {
        "schema": "kamerton.wrong-answer-census/v1",
        "binding": binding,
        "status": "complete",
        "wrong_answer": "reference_multiplied_by_two",
        "rows": retained,
        "totals": totals,
        "comparison_count": len(retained),
        "bound_only_inventory": bound_only,
        "exact_kats_in_scope": False,
        "all_rejected": totals["accepted"] == 0 and totals["no_evidence"] == 0,
        "publication_authority": "none",
    }


def census_binding(source_root: Path, suite_sha256: str) -> JsonObject:
    sources = source_root / "canonical-reference/src/kamerton_canonical"
    paths = [*sources.rglob("*.py"), *Path(__file__).parent.glob("*.py")]
    relative_paths = tuple(sorted(path.relative_to(source_root).as_posix() for path in paths))
    try:
        identity = verified_input_tree(source_root, relative_paths)
    except BenchmarkSourceError as error:
        raise BenchmarkError("BENCH_CENSUS_SOURCE", str(error)) from error
    return {
        "source_commit": identity.commit,
        "source_tree": identity.tree,
        "source_object_format": identity.object_format,
        "suite_sha256": suite_sha256,
        "TOL-001": sha256_bytes(read_regular_file(source_root / "spec/decisions/TOL-001.json")),
        "calibration_sha256": sha256_bytes(
            read_regular_file(source_root / "spec/assets/tolerance/calibration.json")
        ),
        "judge_sources_sha256": sha256_bytes(
            canonical_json_bytes(
                {
                    path.relative_to(source_root).as_posix(): sha256_bytes(read_regular_file(path))
                    for path in sorted(paths)
                }
            )
        ),
    }


def judge_outcome(good: object, wrong: object) -> str:
    """An unavailable positive control cannot prove sensitivity to a wrong answer."""
    wrong_passed = getattr(wrong, "passed", None)
    if getattr(good, "passed", None) is not True or not isinstance(
        getattr(wrong, "passed", None), bool
    ):
        return "no_evidence"
    return "accepted" if wrong_passed else "rejected"


def run_census(source_root: Path, answers_root: Path) -> JsonObject:
    # Import only for this explicit command: ordinary build/import never loads an engine.
    suite_comparisons = cast(
        Callable[[Path, Path], tuple[Iterator[JsonObject], str]],
        import_module(".census_suite", __package__).suite_comparisons,
    )

    rows, suite_sha = suite_comparisons(source_root, answers_root)
    before = census_binding(source_root, suite_sha)
    record = census_record(rows, before)
    if census_binding(source_root, suite_sha) != before:
        raise BenchmarkError("BENCH_CENSUS_SOURCE_CHANGED", "census inputs changed during the run")
    return record


def validate_census(record: JsonObject, binding: JsonObject, expected_ids: set[str]) -> bool:
    """A truncated, old or incomplete census never supplies publication evidence."""
    if (
        record.get("schema") != "kamerton.wrong-answer-census/v1"
        or record.get("status") != "complete"
        or record.get("binding") != binding
    ):
        return False
    rows = [
        require_object(value, "census row")
        for value in require_array(record.get("rows"), "census rows")
    ]
    if {str(row.get("comparison_id")) for row in rows} != expected_ids:
        return False
    replayed = census_record(rows, binding)
    return (
        all(
            record.get(key) == replayed[key]
            for key in ("totals", "comparison_count", "all_rejected", "wrong_answer")
        )
        and replayed["all_rejected"] is True
    )
