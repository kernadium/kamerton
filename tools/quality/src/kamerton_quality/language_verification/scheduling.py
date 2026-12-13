"""Parallel CPU-only language scheduling beside one serialized GPU queue and timing summaries."""

from __future__ import annotations

import contextvars
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .. import integrated_gpu_authority, machine_concurrency, resource_classification
from ..coverage_core import coverage_gate
from . import capture, results, session
from .model import Language

CollectOne = Callable[[Language, session.Session, str], results.Collected]


@dataclass(frozen=True, slots=True)
class ScheduleContext:
    ordered: tuple[Language, ...]
    kept: Mapping[str, Mapping[str, object]]
    current: session.Session
    comparison: str
    document: dict[str, object]


def _reads_dotnet(language: Language) -> bool:
    return any(
        resource_classification.reads_built_dotnet_runners(component.component_id, gate_name)
        for component in language.components
        for gate_name in component.gates
    )


def partition_languages(
    ordered: Sequence[Language],
    kept: Mapping[str, Mapping[str, object]],
    current: session.Session,
) -> tuple[tuple[Language, ...], tuple[Language, ...]]:
    """Split unkept languages into independent CPU-only families and one serialized GPU queue."""
    cpu: list[Language] = []
    gpu: list[Language] = []
    for language in ordered:
        if language.language_id in kept:
            continue
        collects = (
            current.collects(language.language_id)
            and current.coverage_failure is None
            and language.part_id is not None
        )
        uses_gpu = resource_classification.language_uses_gpu(
            language.components,
            root=current.state.root,
            part_id=language.part_id,
            collects_coverage=collects,
            coverage_scope=current.coverage_scope,
        )
        (gpu if uses_gpu else cpu).append(language)
    return tuple(cpu), tuple(gpu)


def _language_progress(row: results.Collected) -> dict[str, object]:
    return {
        "status": "collected",
        "ordinary_passed": row.ordinary_passed,
        "errors": list(row.errors),
    }


def _collect_sequential(
    context: ScheduleContext, collect_one: CollectOne
) -> list[results.Collected]:
    observed: list[results.Collected] = []
    for language in context.ordered:
        if language.language_id in context.kept:
            continue
        collected = collect_one(language, context.current, context.comparison)
        observed.append(collected)
        context.document["languages"] = {
            row.language.language_id: _language_progress(row) for row in observed
        }
        coverage_gate.write_canonical_json(
            context.current.attempt / "report.json", context.document
        )
        if context.current.fail_fast and (not collected.ordinary_passed or collected.errors):
            break
    return observed


def _run_parallel(
    context: ScheduleContext,
    buckets: tuple[tuple[Language, ...], tuple[Language, ...]],
    workers: int,
    collect_one: CollectOne,
) -> list[results.Collected]:
    cpu_families, gpu_queue = buckets
    unkept = tuple(row for row in context.ordered if row.language_id not in context.kept)
    order_index = {row.language_id: index for index, row in enumerate(unkept)}
    report_lock = threading.Lock()
    dotnet_done = threading.Event()
    if not any(row.language_id == "dotnet" for row in unkept):
        dotnet_done.set()
    collected_by_id: dict[str, results.Collected] = {}

    def record(collected: results.Collected) -> None:
        with report_lock:
            collected_by_id[collected.language.language_id] = collected
            in_order = [
                collected_by_id[key] for key in sorted(collected_by_id, key=order_index.__getitem__)
            ]
            context.document["languages"] = {
                row.language.language_id: _language_progress(row) for row in in_order
            }
            coverage_gate.write_canonical_json(
                context.current.attempt / "report.json", context.document
            )

    def run_cpu(language: Language) -> None:
        try:
            if _reads_dotnet(language):
                dotnet_done.wait()
            record(collect_one(language, context.current, context.comparison))
        finally:
            if language.language_id == "dotnet":
                dotnet_done.set()

    def run_gpu_queue() -> None:
        for language in gpu_queue:
            record(collect_one(language, context.current, context.comparison))

    plan = integrated_gpu_authority.active_plan()
    gpu_lock = None if plan is None else plan.authority.lock_path
    pool_size = min(workers, len(cpu_families) + (1 if gpu_queue else 0))
    futures: list[Future[None]] = []
    with (
        machine_concurrency.using_lane_controls(workers, gpu_lock=gpu_lock),
        capture.using_python_coverage_lock(threading.Lock()),
        ThreadPoolExecutor(max_workers=pool_size) as pool,
    ):
        if gpu_queue:
            futures.append(pool.submit(contextvars.copy_context().run, run_gpu_queue))
        ordered_cpu = sorted(cpu_families, key=_reads_dotnet)
        futures.extend(
            pool.submit(contextvars.copy_context().run, run_cpu, language)
            for language in ordered_cpu
        )
        for future in futures:
            future.result()
    return [
        collected_by_id[row.language_id] for row in unkept if row.language_id in collected_by_id
    ]


def collect_scheduled(context: ScheduleContext, collect_one: CollectOne) -> list[results.Collected]:
    """Run independent CPU-only families in parallel beside one serialized GPU queue."""
    workers = resource_classification.worker_count()
    cpu_families, gpu_queue = partition_languages(context.ordered, context.kept, context.current)
    parallel_eligible = (
        not context.current.fail_fast
        and workers > 1
        and (len(cpu_families) > 1 or (bool(cpu_families) and bool(gpu_queue)))
    )
    if not parallel_eligible:
        return _collect_sequential(context, collect_one)
    return _run_parallel(context, (cpu_families, gpu_queue), workers, collect_one)


def _ordinary_timings(log: Path) -> list[dict[str, object]]:
    if not log.is_file():
        return []
    rows: list[dict[str, object]] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        elapsed = parsed.get("elapsed_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
            continue
        rows.append(
            {
                "component_id": parsed.get("component_id"),
                "gate_id": parsed.get("gate_id"),
                "command_index": parsed.get("command_index"),
                "elapsed_seconds": float(elapsed),
            }
        )
    return rows


def _coverage_timings(collector: Path) -> list[dict[str, object]]:
    execution = collector / "execution.json"
    if not execution.is_file():
        return []
    try:
        parsed = json.loads(execution.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return []
    raw_timings = parsed.get("command_timings") if isinstance(parsed, dict) else None
    commands = parsed.get("commands") if isinstance(parsed, dict) else None
    if not isinstance(raw_timings, dict):
        return []
    ordered_ids = (
        [
            str(item["id"])
            for item in commands
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]
        if isinstance(commands, list)
        else list(raw_timings)
    )
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    for command_id in (*ordered_ids, *raw_timings):
        if command_id in seen or command_id not in raw_timings:
            continue
        seen.add(command_id)
        elapsed = raw_timings[command_id]
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
            continue
        rows.append({"id": command_id, "elapsed_seconds": float(elapsed)})
    return rows


def _sum_seconds(rows: Sequence[Mapping[str, object]]) -> float:
    return sum(float(cast(float, row["elapsed_seconds"])) for row in rows)


def command_timings_document(
    current: session.Session, observed: Sequence[results.Collected]
) -> dict[str, object]:
    """Summarize per-command wall-clock durations recorded in an integrated attempt."""
    preflight = [
        {"id": command_id, "elapsed_seconds": float(elapsed)}
        for command_id, elapsed in current.preflight_timings.items()
    ]
    by_language: dict[str, object] = {}
    for row in observed:
        ordinary = _ordinary_timings(row.directory / "ordinary.jsonl")
        coverage = _coverage_timings(row.directory / "collector")
        by_language[row.language.language_id] = {
            "ordinary": ordinary,
            "coverage_commands": coverage,
            "ordinary_elapsed_seconds": _sum_seconds(ordinary),
            "coverage_elapsed_seconds": _sum_seconds(coverage),
        }
    return {
        "preflight": preflight,
        "preflight_elapsed_seconds": _sum_seconds(preflight),
        "languages": by_language,
    }
