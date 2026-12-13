"""Language orchestration over existing gate and collector executors."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

from .. import fail_fast as _fail_fast
from .. import (
    gate_registry,
    integrated_gpu_authority,
    machine_concurrency,
    resource_classification,
)
from ..coverage_core import coverage_gate
from ..coverage_evidence import coverage_raw_reuse as reuse
from ..coverage_execution import coverage_outer
from . import capture, quick_checks, reporting, results, scheduling, session, state
from .model import Language, languages


def _ordinary(
    language: Language,
    current: session.Session,
    comparison: str,
    errors: list[str],
    covered: gate_registry.CoveredTests | None = None,
) -> bool:
    directory = current.attempt / language.language_id
    try:
        with _fail_fast.fail_fast_scope(current.fail_fast):
            passed, failure = capture.run_ordinary(
                current.state.root, language, comparison, directory / "ordinary.jsonl", covered
            )
    except Exception as error:
        errors.append(f"ordinary: {type(error).__name__}: {error}")
        return False
    if failure:
        errors.append(failure)
    return passed


def _part(
    language: Language, current: session.Session, errors: list[str]
) -> reuse.CoveragePart | None:
    if (
        not current.collects(language.language_id)
        or current.coverage_failure is not None
        or language.part_id is None
    ):
        return None
    directory = current.attempt / language.language_id
    try:
        part, failures = capture.run_part(
            current,
            language.part_id,
            directory / "collector",
            fail_fast=current.fail_fast,
            scope=current.coverage_scope,
        )
    except Exception as error:
        errors.append(f"collector: {type(error).__name__}: {error}")
        return None
    errors.extend(failures)
    return part


def _collect_steps(
    language: Language,
    current: session.Session,
    comparison: str,
    directory: Path,
    errors: list[str],
) -> tuple[bool, reuse.CoveragePart | None]:
    if current.collects(language.language_id) and current.coverage_failure is None:
        approved = capture.approved_tests(
            current.state.root, language, scope=current.coverage_scope
        )
    else:
        approved = {}
    if approved and language.part_id is not None:
        # The approved duplicate tests run once, under coverage; the ordinary pass then reuses
        # that run's results and runs any test whose reuse is refused.
        before = capture.reuse_context(current)
        part = _part(language, current, errors)
        session.require_unchanged(current)
        if current.fail_fast and (part is None or errors):
            _fail_fast.write_stopped_ordinary_log(
                directory / "ordinary.jsonl",
                state.ordinary_components(language.components, root=current.state.root),
            )
            return False, part
        covered = capture.covered_tests(current, approved, part, directory / "collector", before)
        return _ordinary(language, current, comparison, errors, covered), part
    ordinary = _ordinary(language, current, comparison, errors)
    session.require_unchanged(current)
    if current.fail_fast and (not ordinary or errors):
        return ordinary, None
    return ordinary, _part(language, current, errors)


def _collect(language: Language, current: session.Session, comparison: str) -> results.Collected:
    session.require_unchanged(current)
    directory = current.attempt / language.language_id
    errors: list[str] = []
    try:
        directory.mkdir()
    except OSError as error:
        errors.append(f"ordinary: {type(error).__name__}: {error}")
    ordinary, part = _collect_steps(language, current, comparison, directory, errors)
    after = session.require_unchanged(current)
    log = directory / "ordinary.jsonl"
    try:
        digest = hashlib.sha256(log.read_bytes()).hexdigest() if log.is_file() else ""
    except OSError as error:
        errors.append(f"ordinary log: {type(error).__name__}: {error}")
        digest = ""
    return results.Collected(language, directory, ordinary, part, tuple(errors), after, digest)


def _paths(root: Path, state_path: Path | None, output: Path) -> None:
    if (
        output.exists()
        or output.is_symlink()
        or not output.is_relative_to(root / "build")
        or output.parent.resolve() != output.parent
    ):
        raise ValueError("language attempt requires a fresh contained build directory")
    if state_path is not None and (
        not state_path.is_relative_to(root / "build")
        or state_path.parent.resolve() != state_path.parent
    ):
        raise ValueError("language pass state must remain in the current build root")
    output.mkdir(parents=True)


def _unavailable(
    document: dict[str, object], ordered: tuple[Language, ...], error: Exception
) -> None:
    document.update(status="failed", admission_failure=f"{type(error).__name__}: {error}")
    document["languages"] = {
        row.language_id: {
            "status": "unavailable",
            "blocked_by": "source/runtime/policy admission",
            "reason": str(error),
        }
        for row in ordered
    }


def _cleanup_owned_round(
    current: session.Session,
    observed: list[results.Collected],
    verdicts: Mapping[str, Mapping[str, object]],
    document: dict[str, object],
) -> None:
    try:
        document["owned_round_cleanup"] = session.finish_owned_round(
            current,
            dotnet_collected=any(
                row.part is not None and row.part.part_id == "dotnet" for row in observed
            ),
            dotnet_retained=current.coverage_failure is None
            and current.collects("dotnet")
            and verdicts.get("dotnet", {}).get("status") == "retained_pass",
            dotnet_suspended=current.coverage_failure is None and not current.collects("dotnet"),
        )
    except Exception as error:
        document.update(
            status="failed",
            owned_round_cleanup={
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def _stopped_languages(
    ordered: tuple[Language, ...], reason: str
) -> dict[str, Mapping[str, object]]:
    return {
        row.language_id: {
            "status": "unavailable",
            "disposition": "stopped_fail_fast",
            "reason": reason,
        }
        for row in ordered
    }


def _collect_all(
    ordered: tuple[Language, ...],
    kept: Mapping[str, Mapping[str, object]],
    current: session.Session,
    comparison: str,
    document: dict[str, object],
) -> list[results.Collected]:
    context = scheduling.ScheduleContext(ordered, kept, current, comparison, document)
    return scheduling.collect_scheduled(context, _collect)


def _record_early_stop(document: dict[str, object], stopped_after: str, rows_not_run: int) -> None:
    early = _fail_fast.early_stop_document(stopped_after, rows_not_run)
    document.update(stopped_early=True, fail_fast=early, summary=early["summary"])
    print(str(early["summary"]), file=sys.stderr, flush=True)


def _language_early_stop(
    ordered: tuple[Language, ...],
    observed: list[results.Collected],
    verdicts: Mapping[str, Mapping[str, object]],
) -> tuple[str, int] | None:
    if not observed:
        return None
    failing = observed[-1]
    first_ord, stopped_ord = _fail_fast.first_failed_ordinary_row(
        failing.directory / "ordinary.jsonl"
    )
    first_cov, stopped_cov = None, 0
    collector = failing.directory / "collector" / "execution.json"
    if collector.is_file():
        try:
            commands = json.loads(collector.read_text(encoding="utf-8")).get("commands", [])
            if isinstance(commands, list):
                first_cov, stopped_cov = _fail_fast.first_failed_coverage_row(commands)
        except OSError, ValueError:
            pass
    stopped_langs = [
        row
        for row in ordered
        if verdicts.get(row.language_id, {}).get("disposition") == _fail_fast.STOPPED_FAIL_FAST
    ]
    unrun_langs = sum(_fail_fast.component_row_count(row.components) for row in stopped_langs)
    rows_not_run = stopped_ord + stopped_cov + unrun_langs
    if rows_not_run == 0 and not stopped_langs:
        return None
    return first_ord or first_cov or failing.language.language_id, rows_not_run


def _fill_stopped_verdicts(
    ordered: tuple[Language, ...],
    verdicts: dict[str, Mapping[str, object]],
    *,
    fail_fast: bool,
) -> None:
    if not fail_fast:
        return
    for row in ordered:
        verdicts.setdefault(
            row.language_id,
            {
                "status": "unavailable",
                "disposition": "stopped_fail_fast",
                "reason": "stopped after earlier language failure (--fail-fast)",
            },
        )


def _execute(
    current: session.Session,
    ordered: tuple[Language, ...],
    comparison: str,
    state_path: Path | None,
    document: dict[str, object],
) -> int:
    root, output = current.state.root, current.attempt
    outcome = state.select_passes_explained(
        root, ordered, state.load_state(state_path), current.runtime
    )
    kept, refusals = outcome.kept, outcome.refusals
    print(outcome.reason, file=sys.stderr, flush=True)
    document.update(
        source=dict(current.source),
        selection_reason=outcome.reason,
        selection_refusals=refusals,
        coverage_preflight_failure=current.coverage_failure,
        integrity_part=state.part_document(current.integrity)
        if current.integrity is not None
        else None,
    )
    observed: list[results.Collected] = []
    verdicts: dict[str, Mapping[str, object]] = {}
    try:
        observed = _collect_all(ordered, kept, current, comparison, document)
        session.require_unchanged(current)
        decision = (
            coverage_gate.load_coverage_decision(current.state.paths)
            if current.coverage_policy is None or not current.coverage_policy.all_suspended
            else {}
        )
        passes, verdicts = results.finish(tuple(observed), kept, current, decision)
        _fill_stopped_verdicts(ordered, verdicts, fail_fast=current.fail_fast)
        session.require_unchanged(current)
        document.update(
            languages=verdicts,
            command_timings=scheduling.command_timings_document(current, observed),
            unreferenced_attempts=reporting.unreferenced_attempts(output, passes),
        )
        state.write_state(state_path, passes)
        globals_passed = all(
            row.get("status") == "passed"
            for row in cast(tuple[Mapping[str, object], ...], document["quick_globals"])
        )
        passed = (
            current.coverage_failure is None
            and globals_passed
            and all(row["status"] in {"passed", "retained_pass"} for row in verdicts.values())
        )
        document["status"] = (
            ("passed_with_retained_passes" if kept else "passed") if passed else "failed"
        )
        if current.fail_fast and not passed:
            early = _language_early_stop(ordered, observed, verdicts)
            if early is not None:
                _record_early_stop(document, *early)
        return 0 if passed else 1
    finally:
        _cleanup_owned_round(current, observed, verdicts, document)


def _record_quick_global_early_stop(
    document: dict[str, object],
    ordered: tuple[Language, ...],
    globals_observed: tuple[Mapping[str, object], ...],
) -> None:
    document["languages"] = _stopped_languages(
        ordered, "stopped after quick-global failure (--fail-fast)"
    )
    first_failed = next(
        (
            f"quick_global:{row['check_id']}"
            for row in globals_observed
            if row.get("disposition") != _fail_fast.STOPPED_FAIL_FAST
            and row.get("status") != "passed"
        ),
        "quick_globals",
    )
    unrun_globals = sum(
        1 for row in globals_observed if row.get("disposition") == _fail_fast.STOPPED_FAIL_FAST
    )
    unrun_languages = sum(_fail_fast.component_row_count(row.components) for row in ordered)
    _record_early_stop(document, first_failed, unrun_globals + unrun_languages)


def run(
    root: Path,
    comparison: str,
    state_path: Path | None,
    output: Path,
    *,
    fail_fast: bool = False,
) -> int:
    """A partial report is never a full-generation receipt or release qualification."""
    resource_classification.worker_count()  # invalid lane settings refuse before launch
    machine_concurrency.memory_reserve_bytes()
    _paths(root, state_path, output)
    components = gate_registry.validate_quality_registry(root / "spec/quality-gates.json", root)
    ordered = languages(components)
    document: dict[str, object] = {
        "schema": "kamerton.language-verification/v1",
        "status": "failed",
        "languages": {},
    }
    with (
        coverage_outer.outer_run_lock(root),
        integrated_gpu_authority.integrated_run(root, fail_fast=fail_fast),
    ):
        current = None
        try:
            current = session.admit(root, output)
            if fail_fast:
                current = replace(current, fail_fast=True)
            document["source"] = dict(current.source)
            document["runtime"] = asdict(current.runtime)
            if current.coverage_policy is not None:
                document["development_coverage"] = current.coverage_policy.document()
            globals_observed = quick_checks.run(root, comparison, components, fail_fast=fail_fast)
            document["quick_globals"] = globals_observed
            session.require_unchanged(current)
            if fail_fast and any(row.get("status") != "passed" for row in globals_observed):
                _record_quick_global_early_stop(document, ordered, globals_observed)
                return 1
            current = session.prepare(current)
            return _execute(current, ordered, comparison, state_path, document)
        except session.AdmissionError as error:
            _unavailable(document, ordered, error)
            return 1
        finally:
            if current is not None and "owned_round_cleanup" not in document:
                document["owned_round_cleanup"] = session.finish_owned_round(
                    current, dotnet_collected=False
                )
            coverage_gate.write_canonical_json(output / "report.json", document)
