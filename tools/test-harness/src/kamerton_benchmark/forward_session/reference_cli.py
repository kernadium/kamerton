"""Commands that compute reference answers for a prepared plan and check a published result.

The canonical reference is imported only when one of these commands runs, as plan preparation
does, so the rest of the command line does not load it.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import cast

from ..jsonio import BenchmarkError, JsonObject
from ..storage.store import FileStore
from .reference.words import NOT_ASSESSED_AGAINST_TOL001, reference_reason_words
from .reference_weights import WEIGHTS_DIRECTORY


def _answer_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    """Answers from the engine weights cached under this command's state root.

    Batch 1 answers each cycle input; a larger batch answers its distinct examples once.
    """
    module = importlib.import_module(__package__ + ".reference_examples")
    return cast(
        JsonObject,
        module.compute_plan_answers(
            root,
            arguments.plan,
            store.root / WEIGHTS_DIRECTORY,
            selected=arguments.weights,
            cross_check=arguments.cross_check_initialization,
        ),
    )


def _check_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    """Record the check beside a result below this command's state root."""
    state = store.root.resolve(strict=True)
    bundle = Path(arguments.bundle).resolve(strict=True)
    if not bundle.is_relative_to(state / "results"):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "the result is not below the state root")
    module = importlib.import_module(__package__ + ".reference_check")
    record, retained = cast(
        tuple[JsonObject, bool],
        module.record_reference_check(
            root,
            store,
            store.root / bundle.relative_to(state),
        ),
    )
    refusal = reference_check_refusal(module, record)
    if refusal is not None:
        raise refusal
    suffix = (
        " (within the 10% line; not assessed against TOL-001)"
        if record.get("reason") == NOT_ASSESSED_AGAINST_TOL001
        else ""
    )
    summary = f"{record['outcome']}: {record['compared_value_count']} values compared{suffix}"
    return {"kind": "reference_check", "record": record, "retained": retained, "summary": summary}


def reference_check_refusal(module: ModuleType, record: JsonObject) -> BenchmarkError | None:
    """The error that names an outcome other than within_tolerance: a check that did not pass.

    Every outcome that is not "within the tolerance" fails the command, with its own code, so a
    script cannot read an output outside the tolerance, or one that nothing judged, as a success.
    The record beside the result is kept for every outcome but no_evidence, which compared nothing.
    """
    outcome = record["outcome"]
    reason = str(record["reason"])
    compared = record["compared_value_count"]
    if outcome == "within_tolerance":
        return None
    if outcome == "outside_tolerance":
        detail = reference_reason_words(reason)
        return BenchmarkError(
            "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
            f"the output failed the check: {detail} ({compared} values compared); the record "
            "beside the result keeps the differences",
        )
    if outcome == "not_assessed":
        return BenchmarkError(
            "BENCH_REFERENCE_NOT_ASSESSED",
            f"no tolerance judged the output ({reason}; {compared} values compared), so the "
            "check does not pass; the record beside the result keeps the differences",
        )
    if outcome == "no_evidence":
        return BenchmarkError(
            "BENCH_REFERENCE_NO_EVIDENCE",
            f"{module.NO_EVIDENCE_WORDS[reason]} ({reason}): no value was compared, "
            "so the check does not pass",
        )
    raise BenchmarkError("BENCH_REFERENCE_CHECK", f"the check record states outcome {outcome!r}")


def register_reference_commands[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    answer = commands.add_parser(
        "reference-answer",
        help=(
            "compute and store the canonical reference's forward answers for a prepared plan; "
            "recorded answer-generation and weight-load elapsed timings are diagnostic costs, not "
            "an engine time or library reference. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    answer.add_argument("--plan", required=True, type=Path, help="prepared plan.json")
    answer.add_argument("--weights", help="SHA-256 of the cached weights, when engines differ")
    answer.add_argument(
        "--cross-check-initialization",
        action="store_true",
        help="also initialize from the seed and require the same weights (slow; off by default)",
    )
    finish(answer, "reference-answer", _answer_command)
    check = commands.add_parser(
        "reference-check",
        help=(
            "compare a published forward-session result with its stored reference answers. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    check.add_argument("--bundle", required=True, type=Path, help="published result folder")
    finish(check, "reference-check", _check_command)


__all__ = ["reference_check_refusal", "register_reference_commands"]
