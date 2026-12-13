"""Campaign duration receipt discovery, binding verification, and public facade.

Release builds accept run durations strictly from verified JSON run summaries (pinned Git
run-durations/*.json blobs or explicit JSON summaries bound by source_commit and route coverage).
Console log parsing is restricted to non-release preview builds and binds follow-up logs strictly
by matching source-commit header or the reviewed legacy Dec-7 SHA-256 manifest.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_string
from kamerton_benchmark.runtime.git_runner import GitRunner

from .git_source import object_bytes, run_duration_blob_entries
from .run_duration_console import (
    LEGACY_DEC7_FOLLOWUP_SHA256S,
    LEGACY_DEC7_PRIMARY_CONSOLE_SHA256,
    LEGACY_DEC7_RESULTS_COMMIT,
    console_header_commit,
    sibling_followup_logs,
    summarize_console_run_durations,
)
from .run_duration_summaries import (
    PINNED_GIT_RUN_DURATIONS_BASIS,
    EngineElapsedDuration,
    RunDurationsSummary,
    format_elapsed_duration,
    format_run_durations_markdown,
    format_run_durations_method_html,
    parse_canonical_summary_bytes,
    read_canonical_summary,
    route_display_names,
    summarize_run_durations_from_summaries,
    summarize_run_durations_from_summary_docs,
)

_DURATION_BLOB = re.compile(rb"100644 blob ([0-9a-f]{40})\t([A-Za-z0-9_.-]+\.json)")


@dataclass(frozen=True, slots=True)
class RunDurationDiscovery:
    """Pinned checkout and source-commit context for locating retained run-duration receipts."""

    revision: str
    checkout: Path
    run_durations_paths: tuple[Path, ...] = ()
    expected_source_commits: tuple[str, ...] = ()
    expected_route_ids: tuple[str, ...] = ()
    executed_route_ids: tuple[str, ...] = ()
    require_campaign_binding: bool = False


def _expand_explicit_duration_paths(
    paths: Sequence[Path], *, json_only: bool = False
) -> tuple[Path, ...]:
    expanded: list[Path] = []
    for raw in paths:
        if raw.is_symlink() or not raw.exists():
            raise ValueError(f"run duration receipt must be an existing regular path: {raw}")
        if raw.is_dir():
            console = raw / "benchmark.console"
            if not json_only and console.is_file() and not console.is_symlink():
                expanded.append(console)
                expanded.extend(
                    sibling_followup_logs(
                        raw, primary_path=console, expected_commit=console_header_commit(console)
                    )
                )
                continue
            json_files = sorted(
                item for item in raw.glob("*.json") if item.is_file() and not item.is_symlink()
            )
            if not json_files:
                if json_only and console.is_file() and not console.is_symlink():
                    raise ValueError(
                        "release results require verified JSON run-duration summaries, "
                        "not console logs"
                    )
                raise ValueError(f"run duration receipt directory contains no receipts: {raw}")
            expanded.extend(json_files)
            continue
        if not raw.is_file():
            raise ValueError(f"run duration receipt must be a regular file: {raw}")
        if json_only and raw.suffix != ".json":
            raise ValueError(
                "release results require verified JSON run-duration summaries, not console logs"
            )
        expanded.append(raw)
        if not json_only and raw.name == "benchmark.console" and len(paths) == 1:
            expanded.extend(
                sibling_followup_logs(
                    raw.parent, primary_path=raw, expected_commit=console_header_commit(raw)
                )
            )
    return tuple(dict.fromkeys(expanded))


def resolve_run_duration_files(
    checkout: Path,
    *,
    run_durations_paths: Sequence[Path] = (),
    expected_source_commits: Sequence[str] = (),
    json_only: bool = False,
) -> tuple[Path, ...]:
    """Return external run-duration receipt files bound to this results pin, if any.

    Release builds (`json_only=True`) resolve only explicit JSON summaries and never console logs
    or loose sibling folders. Non-release preview builds may also resolve a commit-matched
    benchmark.console beside the pinned results checkout with strictly verified follow-up logs.
    """
    if run_durations_paths:
        return _expand_explicit_duration_paths(run_durations_paths, json_only=json_only)
    if json_only:
        return ()
    expected = frozenset(expected_source_commits)
    if not expected:
        return ()
    folder = checkout.parent.resolve()
    if not folder.is_dir():
        return ()
    console = folder / "benchmark.console"
    if console.is_file() and not console.is_symlink():
        header_commit = console_header_commit(console)
        if header_commit is not None and header_commit in expected:
            return (
                console,
                *sibling_followup_logs(folder, primary_path=console, expected_commit=header_commit),
            )
    return ()


def _verify_route_coverage(summary: RunDurationsSummary, query: RunDurationDiscovery) -> None:
    if not query.require_campaign_binding:
        return
    observed_routes = {entry.route_id for entry in summary.engine_durations}
    if query.expected_route_ids:
        unknown = observed_routes - frozenset(query.expected_route_ids)
        if unknown:
            raise ValueError(
                "run duration receipts name route(s) outside the pinned results roster: "
                + ", ".join(sorted(unknown))
            )
    if query.executed_route_ids:
        missing = frozenset(query.executed_route_ids) - observed_routes
        if missing:
            raise ValueError(
                "run duration receipts do not cover every executed route in the release pin: "
                + ", ".join(sorted(missing))
            )


def _verify_summary_campaign_binding(
    docs: Sequence[JsonObject],
    summary: RunDurationsSummary,
    query: RunDurationDiscovery,
    *,
    pinned_in_git: bool,
) -> None:
    expected_commits = frozenset(query.expected_source_commits)
    for doc in docs:
        raw_commit = doc.get("source_commit")
        if raw_commit is not None:
            commit = require_string(raw_commit, "run summary source_commit")
            if expected_commits and commit not in expected_commits:
                raise ValueError(
                    "run duration summary source_commit does not match the pinned results"
                )
        elif query.require_campaign_binding:
            origin = "pinned Git" if pinned_in_git else "explicit"
            raise ValueError(
                f"{origin} release run duration summary lacks a verified source_commit binding"
            )
    _verify_route_coverage(summary, query)


def _verify_console_campaign_binding(
    console_path: Path, summary: RunDurationsSummary, query: RunDurationDiscovery
) -> None:
    if query.require_campaign_binding:
        raise ValueError(
            "release results require verified JSON run-duration summaries, not console logs"
        )
    expected_commits = frozenset(query.expected_source_commits)
    header_commit = console_header_commit(console_path)
    if expected_commits and header_commit is not None and header_commit not in expected_commits:
        raise ValueError("explicit run console log source commit does not match the pinned results")
    _verify_route_coverage(summary, query)


def _summarize_git_duration_blobs(
    root: Path, runner: GitRunner, entries: Sequence[bytes], query: RunDurationDiscovery
) -> RunDurationsSummary:
    docs: list[JsonObject] = []
    for entry in entries:
        matched = _DURATION_BLOB.fullmatch(entry)
        if matched is None:
            raise ValueError("run-durations directory contains a noncanonical or nonregular entry")
        blob_id = matched.group(1).decode("ascii")
        raw = object_bytes(runner, "blob", blob_id)
        try:
            docs.append(parse_canonical_summary_bytes(raw))
        except BenchmarkError as error:
            raise ValueError(f"invalid run-durations summary blob: {error}") from None
    summary = summarize_run_durations_from_summary_docs(
        root, docs, source_basis=PINNED_GIT_RUN_DURATIONS_BASIS
    )
    _verify_summary_campaign_binding(docs, summary, query, pinned_in_git=True)
    return summary


def _summarize_resolved_files(
    root: Path, files: Sequence[Path], query: RunDurationDiscovery
) -> RunDurationsSummary:
    if all(path.suffix == ".json" for path in files):
        docs = [read_canonical_summary(path) for path in files]
        summary = summarize_run_durations_from_summary_docs(
            root, docs, source_basis="harness run summary wall_duration_ns records"
        )
        _verify_summary_campaign_binding(docs, summary, query, pinned_in_git=False)
        return summary
    if query.require_campaign_binding:
        raise ValueError(
            "release results require verified JSON run-duration summaries, not console logs"
        )
    primary = files[0]
    followups = files[1:]
    summary = summarize_console_run_durations(
        primary, followup_paths=followups, route_names=route_display_names(root)
    )
    _verify_console_campaign_binding(primary, summary, query)
    return summary


def discover_run_durations(
    root: Path,
    runner: GitRunner,
    query: RunDurationDiscovery,
) -> RunDurationsSummary | None:
    """Load retained run-duration evidence from pinned Git JSON, explicit receipts, or preview."""
    json_only = query.require_campaign_binding
    if query.run_durations_paths:
        files = resolve_run_duration_files(
            query.checkout,
            run_durations_paths=query.run_durations_paths,
            expected_source_commits=query.expected_source_commits,
            json_only=json_only,
        )
        return _summarize_resolved_files(root, files, query)
    git_entries = run_duration_blob_entries(runner, query.revision)
    if git_entries:
        return _summarize_git_duration_blobs(root, runner, git_entries, query)
    if json_only:
        return None
    files = resolve_run_duration_files(
        query.checkout,
        expected_source_commits=query.expected_source_commits,
        json_only=False,
    )
    if not files:
        return None
    return _summarize_resolved_files(root, files, query)


__all__ = [
    "LEGACY_DEC7_FOLLOWUP_SHA256S",
    "LEGACY_DEC7_PRIMARY_CONSOLE_SHA256",
    "LEGACY_DEC7_RESULTS_COMMIT",
    "PINNED_GIT_RUN_DURATIONS_BASIS",
    "EngineElapsedDuration",
    "RunDurationDiscovery",
    "RunDurationsSummary",
    "discover_run_durations",
    "format_elapsed_duration",
    "format_run_durations_markdown",
    "format_run_durations_method_html",
    "resolve_run_duration_files",
    "route_display_names",
    "summarize_console_run_durations",
    "summarize_run_durations_from_summaries",
    "summarize_run_durations_from_summary_docs",
]
