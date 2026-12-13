"""Bounded parallel scheduling for independent per-language duplication scans."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .duplication_tools import JSCPD_VERSION, PMD_VERSION, DuplicationTools

DEFAULT_WORKERS = 4
SCANNER_THREADS = 2
CPD_JVM_FLAGS = ("-XX:ActiveProcessorCount=2", "-XX:+UseSerialGC")
_PRIORITY_LANGUAGES = frozenset({"rust"})

LanguageResult = tuple[tuple[dict[str, Any], ...], dict[str, Any]]
LanguageScanner = Callable[
    [Path, Path, DuplicationTools, str, tuple[str, ...]],
    LanguageResult,
]


@dataclass(frozen=True, slots=True)
class ScanTarget:
    """One tree/output pair whose per-language partitions can be scanned independently."""

    root: Path
    output: Path
    census: Mapping[str, tuple[str, ...]]
    source_commit: str | None = None


@dataclass(frozen=True, slots=True)
class LanguageTask:
    """One independent language partition inside a named scan target."""

    tag: str
    root: Path
    output: Path
    language: str
    paths: tuple[str, ...]


def bounded_cpd_prefix(command: tuple[str, ...]) -> tuple[str, ...]:
    """Bound JVM worker/GC threads on the pinned Java CLI without altering synthetic test stubs."""
    if command[1:2] == ("-cp",):
        return (command[0], *CPD_JVM_FLAGS, *command[1:])
    return command


def target_tasks(tag: str, target: ScanTarget) -> tuple[LanguageTask, ...]:
    """Expand one scan target into per-language tasks in original census order."""
    return tuple(
        LanguageTask(tag, target.root, target.output, language, paths)
        for language, paths in target.census.items()
    )


def assemble_scan(
    target: ScanTarget,
    results: Mapping[tuple[str, str], LanguageResult],
    *,
    tag: str,
    commit: str,
    scope: Sequence[str],
) -> dict[str, Any]:
    """Assemble per-language scan outputs strictly in original census order."""
    entries: list[dict[str, Any]] = []
    scans: list[dict[str, Any]] = []
    detectors: dict[str, Any] = {}
    for language in target.census:
        measured, raw_summary = results[(tag, language)]
        summary = dict(raw_summary)
        detectors[language] = summary.pop("_detectors", {})
        entries.extend(measured)
        scans.append(summary)
    return {
        "schema": "duplication-scan/v1",
        "min_tokens": 75,
        "tools": {"cpd": PMD_VERSION, "jscpd": JSCPD_VERSION},
        "source_commit": commit,
        "source_state": "git_snapshot" if target.source_commit else "tracked_working_tree",
        "scope": list(scope),
        "scans": scans,
        "detectors": detectors,
        "entries": sorted(entries, key=lambda row: row["fingerprint"]),
    }


def _task_priority(task: LanguageTask) -> tuple[int, int, str, str]:
    return (
        0 if task.language in _PRIORITY_LANGUAGES else 1,
        -len(task.paths),
        task.language,
        task.tag,
    )


def execute_language_tasks(
    tasks: Sequence[LanguageTask],
    tools: DuplicationTools,
    scanner: LanguageScanner,
    *,
    max_workers: int = DEFAULT_WORKERS,
) -> dict[tuple[str, str], LanguageResult]:
    """Execute independent language scans with bounded concurrency and fail-closed cleanup."""
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    results: dict[tuple[str, str], LanguageResult] = {}
    active: list[LanguageTask] = []
    for task in tasks:
        if task.paths:
            active.append(task)
        else:
            results[(task.tag, task.language)] = scanner(
                task.root, task.output, tools, task.language, task.paths
            )
    worker_count = min(max_workers, len(active))
    if worker_count <= 1:
        for task in active:
            results[(task.tag, task.language)] = scanner(
                task.root, task.output, tools, task.language, task.paths
            )
        return results
    ordered = sorted(active, key=_task_priority)
    pool = ThreadPoolExecutor(max_workers=worker_count)
    try:
        futures = {
            pool.submit(scanner, task.root, task.output, tools, task.language, task.paths): task
            for task in ordered
        }
        for future in as_completed(futures):
            task = futures[future]
            try:
                results[(task.tag, task.language)] = future.result()
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results
