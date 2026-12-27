"""Data models and Markdown projection for pinned public preview benchmark results."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal, NamedTuple

from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.preview.preview_routes import EXECUTION_MODE_CAPTION
from kamerton_benchmark.publication.public_rows.validation import PREVIEW_POINTS
from kamerton_benchmark.runtime.git_runner import (
    HEX_OBJECT_ID_PATTERN,
    SHA1_OBJECT_ID_PATTERN,
)

from .ceiling_formatting import (
    MACHINE_REFERENCES_NOTE,
    beaten_reference_footnotes,
    collect_ceiling_escalations,
    format_physical_limit_error_line,
    machine_ceiling_footnotes,
)
from .escalations import audit_ceiling_rows
from .formatting import (
    FRAMING_SENTENCE,
    JAX_GPU_TRAINING_CACHE_NOTE,
    OUTPUT_CHECK_NOTE,
    PYTORCH_COMPARISON_NOTE,
    RANKING_RULE_NOTE,
    TRAINING_CONFORMANCE_NOTE,
    collect_output_check_escalations,
)
from .limitations import (
    PYTORCH_LIMITATIONS_PARAGRAPH,
    SlowEngineLimitation,
    format_slow_engine_limitations_markdown,
)
from .reproduction import Reproduction, template_markdown
from .run_durations import RunDurationsSummary, format_run_durations_markdown

RAW_BASE_URL = "https://raw.githubusercontent.com/kernadium/kamerton-results"
FRONT_PAGE_URL = "https://github.com/kernadium/kamerton-results"
ResultsRequirement = Literal["partial", "complete", "release"]
_DEVICE_ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z", re.ASCII)
_DEVICE_ORDER = ("GPU", "CPU")
_UNTIMED_STATUS_RANK = {"preview": 0, "ran_unusable": 1, "did_not_run": 2, "missing": 3}
_TABLE_HEADER = (
    "| Engine | Place | Device | Provider | Number type | Point | Preview "
    "| Machine references | Output check | Reproduction |"
)
_TABLE_DIVIDER = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"


class ResultIdentity(NamedTuple):
    engine_id: str
    backend_id: str
    provider_id: str
    target: str
    number_type: str
    plan_id: str
    profile_id: str


@dataclass(frozen=True, slots=True)
class ResultsPin:
    checkout: Path
    revision: str
    public_source_revision: str | None = None
    hardware_device_id: str | None = None
    hardware_limits_path: Path | None = None
    earlier_public_source_revision: str | None = None
    run_durations_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if SHA1_OBJECT_ID_PATTERN.fullmatch(self.revision) is None:
            raise ValueError("results revision must be a full lowercase Git commit ID")
        if (
            self.public_source_revision is not None
            and HEX_OBJECT_ID_PATTERN.fullmatch(self.public_source_revision) is None
        ):
            raise ValueError("public source revision must be a full lowercase Git commit ID")
        if (
            self.hardware_device_id is not None
            and _DEVICE_ID_PATTERN.fullmatch(self.hardware_device_id) is None
        ):
            raise ValueError("results hardware device ID must be a lowercase kebab identifier")
        if self.earlier_public_source_revision is not None:
            if self.public_source_revision is None:
                raise ValueError("earlier public source revision requires a public source revision")
            if HEX_OBJECT_ID_PATTERN.fullmatch(self.earlier_public_source_revision) is None:
                raise ValueError(
                    "earlier public source revision must be a full lowercase Git commit ID"
                )
            if self.earlier_public_source_revision == self.public_source_revision:
                raise ValueError(
                    "earlier public source revision must differ from public source revision"
                )


@dataclass(frozen=True, slots=True)
class ResultRow:
    identity: ResultIdentity
    point: str
    engine: str
    device: str
    number_type: str
    status: str
    display: str
    raw_path: str | None
    source_sha256: str | None
    training_label: str | None
    unranked_comparison: bool
    reproduction: Reproduction
    output_check: JsonObject | None = None
    output_check_display: str = ""
    machine_reference: JsonObject | None = None
    machine_reference_display: str = "not measured"
    labels: tuple[str, ...] = ()
    measurement_error: dict[str, object] | None = None
    measured_reference_flagged: bool = False
    median_ns: Decimal | None = None
    rank: int | None = None
    reused_v010_note: str | None = None

    @property
    def ranked_eligible(self) -> bool:
        """Only complete preview rows on ranked routes without labels or errors enter ranking."""
        return (
            self.status == "preview"
            and not self.unranked_comparison
            and not self.labels
            and self.measurement_error is None
        )

    def record(self, revision: str) -> dict[str, object]:
        return {
            "engine_id": self.identity.engine_id,
            "backend_id": self.identity.backend_id,
            "provider_id": self.identity.provider_id,
            "plan_id": self.identity.plan_id,
            "profile_id": self.identity.profile_id,
            "point": self.point,
            "engine": self.engine,
            "device": self.device,
            "number_type": self.number_type,
            "status": self.status,
            "display": self.display,
            "labels": list(self.labels),
            "ranked_eligible": self.ranked_eligible,
            "rank": self.rank,
            "measurement_error": self.measurement_error,
            "measured_reference_flagged": self.measured_reference_flagged,
            "machine_reference": self.machine_reference,
            "machine_reference_display": self.machine_reference_display,
            "output_check": self.output_check,
            "output_check_display": self.output_check_display,
            "raw_url": self.raw_url(revision),
            "source_sha256": self.source_sha256,
            "training_label": self.training_label,
            "unranked_comparison": self.unranked_comparison,
            "reproduction": self.reproduction.record() if self.raw_path is not None else None,
        }

    def raw_url(self, revision: str) -> str | None:
        return None if self.raw_path is None else f"{RAW_BASE_URL}/{revision}/{self.raw_path}"


def _row_table_sort_key(indexed_row: tuple[int, ResultRow]) -> tuple[int, Decimal, int]:
    roster_index, row = indexed_row
    if row.median_ns is not None and row.measurement_error is None:
        return (0, row.median_ns, roster_index)
    status_rank = _UNTIMED_STATUS_RANK.get(row.status, len(_UNTIMED_STATUS_RANK))
    return (1 + status_rank, Decimal(0), roster_index)


def _format_place_cell(row: ResultRow) -> str:
    if row.rank is not None:
        return str(row.rank)
    if row.unranked_comparison:
        return "Comparison"
    return "—"


def _format_table_row(row: ResultRow, revision: str, *, repository_front_page: bool) -> str:
    url = (
        f"{row.raw_path}?raw=1"
        if repository_front_page and row.raw_path is not None
        else row.raw_url(revision)
    )
    cell = row.display if url is None else f"[{row.display}]({url})"
    if row.training_label and row.measurement_error is None:
        cell += f" ({row.training_label})"
    ceiling_cell = row.machine_reference_display
    check_cell = "" if row.raw_path is None else row.output_check_display
    notes = "" if row.raw_path is None else row.reproduction.markdown()
    if row.raw_path is not None and row.reused_v010_note is not None:
        notes = f"{notes}; {row.reused_v010_note}" if notes else row.reused_v010_note
    return (
        f"| {row.engine} | {_format_place_cell(row)} | {row.device} | "
        f"`{row.identity.provider_id}` | {row.number_type} | {row.point} | {cell} | "
        f"{ceiling_cell} | {check_cell} | {notes} |"
    )


def _ordered_point_device_groups(
    rows: tuple[ResultRow, ...],
) -> list[tuple[str, str, list[ResultRow]]]:
    grouped: dict[tuple[str, str], list[tuple[int, ResultRow]]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault((row.point, row.device), []).append((index, row))
    point_order = list(dict.fromkeys((*PREVIEW_POINTS.values(), *(row.point for row in rows))))
    device_order = list(dict.fromkeys((*_DEVICE_ORDER, *(sorted({row.device for row in rows})))))
    ordered: list[tuple[str, str, list[ResultRow]]] = []
    for point in point_order:
        for device in device_order:
            entries = grouped.get((point, device))
            if not entries:
                continue
            entries.sort(key=_row_table_sort_key)
            ordered.append((point, device, [row for _idx, row in entries]))
    return ordered


@dataclass(frozen=True, slots=True)
class PreviewResults:
    revision: str | None = None
    reason: str = "no_eligible_published_results"
    rows: tuple[ResultRow, ...] = ()
    run_durations: RunDurationsSummary | None = None
    slow_engine_limitations: tuple[SlowEngineLimitation, ...] = ()
    measured_on_version_notice: str | None = None
    run_times_measured_on_version_notice: str | None = None
    pytorch_limitations_paragraph: str = PYTORCH_LIMITATIONS_PARAGRAPH

    @property
    def complete(self) -> bool:
        return bool(self.rows) and all(row.status != "missing" for row in self.rows)

    @property
    def metadata_complete(self) -> bool:
        measured = [row.reproduction for row in self.rows if row.status == "preview"]
        return self.complete and bool(measured) and all(item.complete for item in measured)

    @property
    def ceiling_escalations(self) -> tuple[str, ...]:
        return collect_ceiling_escalations(
            [(row.engine, row.device, row.point, row.machine_reference) for row in self.rows]
        )

    @property
    def output_check_escalations(self) -> tuple[str, ...]:
        return collect_output_check_escalations(
            [(row.engine, row.device, row.point, row.status, row.output_check) for row in self.rows]
        )

    def record(self) -> dict[str, object]:
        return {
            "schema": "kamerton.docs-results/v1",
            "results": [row.record(self.revision or "") for row in self.rows],
            "results_commit": self.revision,
            "roster_complete": self.complete,
            "release_metadata_complete": self.metadata_complete,
            "publication_eligible": False,
            "reason": self.reason,
            **(
                {"measured_on_version_notice": self.measured_on_version_notice}
                if self.measured_on_version_notice is not None
                else {}
            ),
        }

    def _intro_lines(self, *, repository_front_page: bool) -> list[str]:
        lines = [
            "# Benchmark results",
            "",
            "**Preview.** Results are preliminary, and interfaces may change.",
            "",
            *(
                (self.measured_on_version_notice, "")
                if self.measured_on_version_notice is not None
                else ()
            ),
            FRAMING_SENTENCE,
            "",
            RANKING_RULE_NOTE,
            "",
        ]
        if any(row.unranked_comparison for row in self.rows):
            lines += [PYTORCH_COMPARISON_NOTE, ""]
        if any(
            row.identity.engine_id == "python_jax"
            and row.identity.target == "GPU"
            and row.identity.profile_id == "network_2_batch16384_adamw32"
            and row.status == "preview"
            for row in self.rows
        ):
            lines += [JAX_GPU_TRAINING_CACHE_NOTE, ""]
        if repository_front_page:
            lines += ["Raw files are relative to this revision of the results repository.", ""]
        else:
            lines += [f"Results commit: `{self.revision}`.", ""]
        if not self.complete:
            lines += ["Partial results: some planned points lack a result file.", ""]
        if not self.metadata_complete:
            lines += [
                "This preview is not ready for publication: release evidence is incomplete.",
                "",
            ]
        return lines

    def _footer_lines(self) -> list[str]:
        lines: list[str] = []
        error_details = [
            format_physical_limit_error_line(row.measurement_error)
            for row in self.rows
            if row.measurement_error is not None
        ]
        if error_details:
            lines.extend(("", "## Measurement error details", "", *error_details))
        if self.run_durations is not None:
            lines.extend(("", format_run_durations_markdown(self.run_durations)))
        if self.slow_engine_limitations:
            lines.extend(
                (
                    "",
                    format_slow_engine_limitations_markdown(
                        self.slow_engine_limitations,
                        pytorch_scope_paragraph=self.pytorch_limitations_paragraph,
                    ),
                )
            )
        ceiling_audit = audit_ceiling_rows(
            [(row.engine, row.device, row.point, row.machine_reference) for row in self.rows]
        )
        footnotes = (
            *beaten_reference_footnotes(ceiling_audit.beaten_measured_reference_points),
            *machine_ceiling_footnotes([row.machine_reference for row in self.rows]),
        )
        lines.extend(
            (
                "",
                MACHINE_REFERENCES_NOTE,
                *([item for note in footnotes for item in ("", note)]),
                "",
                OUTPUT_CHECK_NOTE,
                "",
                TRAINING_CONFORMANCE_NOTE,
                "",
                EXECUTION_MODE_CAPTION,
                "",
                *template_markdown(
                    {
                        row.reproduction.template
                        for row in self.rows
                        if row.reproduction.template is not None
                    }
                ),
            )
        )
        return lines

    def markdown(self, *, repository_front_page: bool = False) -> str:
        if not self.rows or self.revision is None:
            empty = [
                "# Benchmark results",
                "",
                "**Preview.** Results are preliminary, and interfaces may change.",
                "",
                FRAMING_SENTENCE,
                "",
                "No eligible published benchmark results are loaded.",
                "",
            ]
            if self.revision is not None and not repository_front_page:
                empty += [f"Results commit: `{self.revision}`.", ""]
            if not repository_front_page:
                empty += [f"See the [results repository]({FRONT_PAGE_URL}).", ""]
            return "\n".join(empty)
        lines = self._intro_lines(repository_front_page=repository_front_page)
        for point, device, group_rows in _ordered_point_device_groups(self.rows):
            lines.extend((f"## {point} ({device})", "", _TABLE_HEADER, _TABLE_DIVIDER))
            lines.extend(
                _format_table_row(row, self.revision, repository_front_page=repository_front_page)
                for row in group_rows
            )
            lines.append("")
        if lines and lines[-1] == "":
            lines.pop()
        lines.extend(self._footer_lines())
        return "\n".join((*lines, ""))
