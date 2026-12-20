"""Canonical run-summary duration aggregation and Markdown/HTML rendering."""

from __future__ import annotations

import hashlib
import html
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    JsonObject,
    canonical_json_bytes,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from kamerton_benchmark.publication.public_rows.routes import public_result_routes
from kamerton_benchmark.publication.run_duration_export import (
    NON_EXECUTED_TRAINING_STATUSES as _NON_EXECUTED_TRAINING_STATUSES,
)
from kamerton_benchmark.publication.run_duration_export import (
    parse_canonical_run_summary_bytes as parse_canonical_summary_bytes,
)
from kamerton_benchmark.publication.run_duration_export import (
    sanitize_attempt_timing,
    validated_summary_utc_span,
)

from .formatting import format_duration

_NS_PER_SECOND = 1_000_000_000
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3_600
_MAX_WALL_NS = (1 << 62) - 1
_NON_IDENTITY_SUMMARY_FIELDS = frozenset({"output_path", "summary_path", "summary"})
PINNED_GIT_RUN_DURATIONS_BASIS = "pinned results commit run-durations summary records"


@dataclass(frozen=True, slots=True)
class EngineElapsedDuration:
    """Recorded active attempt time spent on one engine route across a run."""

    route_id: str
    engine_name: str
    elapsed_ns: int
    record_count: int


@dataclass(frozen=True, slots=True)
class RunDurationsSummary:
    """Campaign wall span, follow-up attempt work, and per-engine active attempt times."""

    total_elapsed_ns: int
    engine_durations: tuple[EngineElapsedDuration, ...]
    source_basis: str
    active_attempt_elapsed_ns: int | None = None
    initial_attempt_count: int | None = None
    followup_elapsed_ns: int = 0
    followup_attempt_count: int = 0
    followup_log_count: int = 0
    excludes_inter_run_waits: bool = False


def format_elapsed_duration(elapsed_ns: int) -> str:
    """Format a positive elapsed nanosecond duration in plain h / min / s (or sub-second) text."""
    if type(elapsed_ns) is not int or elapsed_ns < 1:
        raise ValueError("elapsed duration must be a positive integer number of nanoseconds")
    if elapsed_ns < _NS_PER_SECOND:
        return format_duration(Decimal(elapsed_ns))
    total_seconds = int(
        (Decimal(elapsed_ns) / Decimal(_NS_PER_SECOND)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )
    hours, rem = divmod(total_seconds, _SECONDS_PER_HOUR)
    minutes, seconds = divmod(rem, _SECONDS_PER_MINUTE)
    if hours:
        return f"{hours} h {minutes} min {seconds} s"
    if minutes:
        return f"{minutes} min {seconds} s"
    return f"{seconds} s"


def read_canonical_summary(path: Path) -> JsonObject:
    """Read and validate one regular canonical JSON summary file."""
    raw = read_regular_file(path, maximum_bytes=MAXIMUM_JSON_BYTES + 1)
    return parse_canonical_summary_bytes(raw)


def _summary_utc_span(summary: JsonObject, summary_wall_ns: int) -> tuple[int, int] | None:
    return validated_summary_utc_span(summary, summary_wall_ns)


def _entry_wall_ns_and_attempts(entry: JsonObject, *, label: str) -> tuple[int, int]:
    _sanitized, total_ns, attempt_count = sanitize_attempt_timing(entry, label=label)
    return total_ns, attempt_count


def _accumulate_run_routes(
    summary: JsonObject,
    totals: dict[str, int],
    counts: dict[str, int],
) -> int:
    if summary.get("dry_run") is not False:
        raise ValueError("run_routes dry-run summaries have no recorded elapsed durations")
    summary_wall = require_integer(
        summary.get("wall_duration_ns"), 1, _MAX_WALL_NS, "run_routes wall_duration_ns"
    )
    entries_sum = 0
    for item in require_array(summary.get("routes"), "run_routes routes"):
        row = require_object(item, "route entry")
        route_id = require_string(row.get("route_id"), "route_id")
        entry_ns, attempt_count = _entry_wall_ns_and_attempts(
            row, label=f"route {route_id} wall_duration_ns"
        )
        entries_sum += entry_ns
        totals[route_id] = totals.get(route_id, 0) + entry_ns
        counts[route_id] = counts.get(route_id, 0) + attempt_count
    if summary_wall < entries_sum:
        raise ValueError(
            "run_routes summary wall_duration_ns is smaller than the sum of its route durations"
        )
    return summary_wall


def _accumulate_training_run(
    summary: JsonObject,
    totals: dict[str, int],
    counts: dict[str, int],
) -> int:
    if summary.get("dry_run") is not False:
        raise ValueError("training_run dry-run summaries have no recorded elapsed durations")
    summary_wall = require_integer(
        summary.get("wall_duration_ns"), 1, _MAX_WALL_NS, "training_run wall_duration_ns"
    )
    entries_sum = 0
    for route_item in require_array(summary.get("routes"), "training_run routes"):
        route_row = require_object(route_item, "training route")
        route_id = require_string(route_row.get("route_id"), "route_id")
        for pt_item in require_array(route_row.get("points"), "training route points"):
            pt = require_object(pt_item, "training point")
            status = pt.get("status")
            if status in _NON_EXECUTED_TRAINING_STATUSES and pt.get("prior_attempt") is None:
                continue
            entry_ns, attempt_count = _entry_wall_ns_and_attempts(
                pt, label=f"training {route_id} wall_duration_ns"
            )
            entries_sum += entry_ns
            totals[route_id] = totals.get(route_id, 0) + entry_ns
            counts[route_id] = counts.get(route_id, 0) + attempt_count
    if summary_wall < entries_sum:
        raise ValueError(
            "training_run summary wall_duration_ns is smaller than the sum of its point durations"
        )
    return summary_wall


def route_display_names(root: Path) -> dict[str, str]:
    """Map route IDs to human-readable public engine and device labels."""
    names: dict[str, str] = {}
    for route in public_result_routes(root):
        label = (
            f"Kamerton's {route.table_name} engine ({route.target})"
            if route.ranked
            else f"{route.table_name} ({route.target}, unranked comparison)"
        )
        names[route.route_id] = label
    return names


def _summary_identity_digest(summary: JsonObject) -> str:
    stripped: JsonObject = {
        key: value for key, value in summary.items() if key not in _NON_IDENTITY_SUMMARY_FIELDS
    }
    return hashlib.sha256(canonical_json_bytes(stripped)).hexdigest()


def _deduplicate_summaries(summaries: Sequence[JsonObject]) -> list[JsonObject]:
    unique: list[JsonObject] = []
    seen_digests: set[str] = set()
    seen_run_ids: dict[tuple[str, str], str] = {}
    for summary in summaries:
        digest = _summary_identity_digest(summary)
        kind = summary.get("kind")
        raw_run_id = summary.get("run_id")
        if isinstance(kind, str) and isinstance(raw_run_id, str) and raw_run_id:
            run_key = (kind, raw_run_id)
            prior = seen_run_ids.get(run_key)
            if prior is not None:
                if prior != digest:
                    raise ValueError(f"conflicting {kind} summaries share run_id {raw_run_id!r}")
                continue
            seen_run_ids[run_key] = digest
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        unique.append(summary)
    return unique


def summarize_run_durations_from_summary_docs(
    root: Path,
    summaries: Sequence[JsonObject],
    *,
    source_basis: str = "harness run summary wall_duration_ns records",
    total_elapsed_ns: int | None = None,
) -> RunDurationsSummary:
    """Sum recorded run wall durations and per-engine active times from canonical summaries."""
    if not summaries:
        raise ValueError("at least one run summary document is required")
    unique_summaries = _deduplicate_summaries(summaries)
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    summary_sum_ns = 0
    for summary in unique_summaries:
        kind = summary.get("kind")
        if kind == "run_routes":
            summary_wall = _accumulate_run_routes(summary, totals, counts)
        elif kind == "training_run":
            summary_wall = _accumulate_training_run(summary, totals, counts)
        else:
            raise ValueError(f"unsupported run summary kind for elapsed times: {kind!r}")
        summary_sum_ns += summary_wall
        _summary_utc_span(summary, summary_wall)
    if total_elapsed_ns is not None:
        if type(total_elapsed_ns) is not int or total_elapsed_ns < 1:
            raise ValueError("total_elapsed_ns must be a positive integer")
        resolved_total = total_elapsed_ns
    else:
        resolved_total = summary_sum_ns
    names = route_display_names(root)
    ordered_ids = [rid for rid in names if rid in totals] + [
        rid for rid in sorted(totals) if rid not in names
    ]
    engine_rows = tuple(
        EngineElapsedDuration(
            route_id=rid,
            engine_name=names.get(rid, rid),
            elapsed_ns=totals[rid],
            record_count=counts[rid],
        )
        for rid in ordered_ids
    )
    active_ns = sum(totals.values())
    return RunDurationsSummary(
        total_elapsed_ns=resolved_total,
        engine_durations=engine_rows,
        source_basis=source_basis,
        active_attempt_elapsed_ns=active_ns if active_ns > 0 else None,
        initial_attempt_count=sum(counts.values()),
        excludes_inter_run_waits=total_elapsed_ns is None,
    )


def summarize_run_durations_from_summaries(
    root: Path,
    summary_paths: Sequence[Path],
    *,
    total_elapsed_ns: int | None = None,
) -> RunDurationsSummary:
    """Compute total and per-engine elapsed times strictly from canonical run summary records."""
    if not summary_paths:
        raise ValueError("at least one run summary file is required")
    docs = [read_canonical_summary(path) for path in summary_paths]
    return summarize_run_durations_from_summary_docs(
        root,
        docs,
        source_basis="harness run summary wall_duration_ns records",
        total_elapsed_ns=total_elapsed_ns,
    )


def _inline_code_html(text: str) -> str:
    parts = text.split("`")
    rendered: list[str] = []
    for index, part in enumerate(parts):
        escaped = html.escape(part)
        rendered.append(f"<code>{escaped}</code>" if index % 2 == 1 else escaped)
    return "".join(rendered)


def format_run_durations_markdown(
    summary: RunDurationsSummary,
    *,
    measured_on_notice: str | None = None,
) -> str:
    """Render campaign wall span, follow-up retry/rerun work, and per-engine active times."""
    lines = ["## Run elapsed times", ""]
    if measured_on_notice:
        lines.extend((measured_on_notice, ""))
    if summary.followup_attempt_count > 0:
        initial = summary.initial_attempt_count or 0
        total_attempts = initial + summary.followup_attempt_count
        active_text = format_elapsed_duration(
            summary.active_attempt_elapsed_ns or summary.total_elapsed_ns
        )
        lines.extend(
            (
                f"First-sweep campaign wall span: "
                f"**{format_elapsed_duration(summary.total_elapsed_ns)}** "
                f"(computed from this run's own records: {summary.source_basis}).",
                "",
                f"Follow-up retry and rerun work: "
                f"**{format_elapsed_duration(summary.followup_elapsed_ns)}** of active "
                f"route-attempt time across **{summary.followup_attempt_count}** follow-up "
                f"attempts in {summary.followup_log_count} logs (reported separately from the "
                "first-sweep wall span, not added as one elapsed span).",
                "",
                f"Total active route-attempt time across all **{total_attempts}** timed attempts "
                f"({initial} initial plus {summary.followup_attempt_count} follow-up): "
                f"**{active_text}**.",
            )
        )
    else:
        if summary.excludes_inter_run_waits:
            lines.append(
                "Total elapsed time across recorded runs (waits between separate runs are not "
                f"counted): **{format_elapsed_duration(summary.total_elapsed_ns)}** "
                f"(computed from this run's own records: {summary.source_basis})."
            )
        else:
            lines.append(
                f"Total elapsed time of this run: "
                f"**{format_elapsed_duration(summary.total_elapsed_ns)}** "
                f"(computed from this run's own records: {summary.source_basis})."
            )
        if (
            summary.active_attempt_elapsed_ns is not None
            and summary.active_attempt_elapsed_ns != summary.total_elapsed_ns
        ):
            lines.extend(
                (
                    "",
                    "Total active route-attempt time across all recorded attempts: "
                    f"**{format_elapsed_duration(summary.active_attempt_elapsed_ns)}**.",
                )
            )
    lines.extend(("", "| Engine | Active attempt time | Timed attempts |", "| --- | --- | --- |"))
    lines.extend(
        f"| {entry.engine_name} | {format_elapsed_duration(entry.elapsed_ns)} | "
        f"{entry.record_count} |"
        for entry in summary.engine_durations
    )
    return "\n".join(lines)


_METHOD_ELAPSED_TIME_NOTE = (
    "An engine's time here includes every fresh start, with its loading and compiling, "
    "so it shows how long a full run takes, not how fast the engine computes."
)


def format_run_durations_method_html(
    summary: RunDurationsSummary,
    *,
    measured_on_notice: str | None = None,
) -> str:
    """Render Guided-readable method-page HTML for run and per-engine elapsed times."""
    if summary.followup_attempt_count > 0:
        initial = summary.initial_attempt_count or 0
        total_attempts = initial + summary.followup_attempt_count
        active_text = format_elapsed_duration(
            summary.active_attempt_elapsed_ns or summary.total_elapsed_ns
        )
        lead = (
            "This run's own logs show the time spent on the whole sweep and on each engine. "
            f"The first sweep lasted {format_elapsed_duration(summary.total_elapsed_ns)} from "
            "start to end. "
            f"Later retries and reruns took {format_elapsed_duration(summary.followup_elapsed_ns)} "
            f"of active engine work across {summary.followup_attempt_count} attempts. "
            "We list the first sweep and follow-up work apart instead of adding them as one "
            "wall span. "
            f"Active engine time across all {total_attempts} attempts was {active_text}. "
            f"{_METHOD_ELAPSED_TIME_NOTE}"
        )
    elif summary.excludes_inter_run_waits:
        lead = (
            "This run's own records show how long the recorded runs and each engine took. "
            f"Recorded runs took {format_elapsed_duration(summary.total_elapsed_ns)} in total. "
            "Waits between separate runs are not counted. "
            f"{_METHOD_ELAPSED_TIME_NOTE}"
        )
    else:
        lead = (
            "This run's own records show how long the whole run and each engine took. "
            f"Total run time was {format_elapsed_duration(summary.total_elapsed_ns)}. "
            f"{_METHOD_ELAPSED_TIME_NOTE}"
        )
    notice_html = f"<p>{_inline_code_html(measured_on_notice)}</p>\n" if measured_on_notice else ""
    rows_html = "".join(
        f"<tr><td>{html.escape(entry.engine_name)}</td>"
        f"<td>{html.escape(format_elapsed_duration(entry.elapsed_ns))}</td>"
        f"<td>{entry.record_count}</td></tr>"
        for entry in summary.engine_durations
    )
    return (
        '\n<h2 id="run-elapsed-times">Run elapsed times</h2>\n'
        f"{notice_html}"
        f"<p>{html.escape(lead)}</p>\n"
        '<table class="data-table"><thead><tr>'
        "<th>Engine</th><th>Active attempt time</th><th>Timed attempts</th>"
        f"</tr></thead><tbody>{rows_html}</tbody></table>\n"
    )


__all__ = [
    "PINNED_GIT_RUN_DURATIONS_BASIS",
    "EngineElapsedDuration",
    "RunDurationsSummary",
    "format_elapsed_duration",
    "format_run_durations_markdown",
    "format_run_durations_method_html",
    "parse_canonical_summary_bytes",
    "read_canonical_summary",
    "route_display_names",
    "summarize_run_durations_from_summaries",
    "summarize_run_durations_from_summary_docs",
]
