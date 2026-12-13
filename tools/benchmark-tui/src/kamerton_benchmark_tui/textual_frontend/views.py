"""The four views. Each renders presentation rows it is handed and keeps only its selection."""

from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import DataTable, Select, Static

from ..machine_interface.readiness import ReadinessReport, ReadinessWarning
from ..presentation.queue_rows import JobRow, RunningRow
from ..presentation.readiness_lines import (
    DEVELOPMENT_ONLY,
    category_name,
    observation_lines,
    observed_text,
)
from ..presentation.result_rows import ReportSummary, ResultRow
from .charts import BarChartView

STATUS_STYLES = {
    "running": ("●", "bold #7dcfff"),
    "started": ("◔", "#e0af68"),
    "interrupted": ("◐", "bold #e0af68"),
    "queued": ("○", "#a9b1d6"),
    "partly run": ("◑", "#7aa2f7"),
    "succeeded": ("✓", "bold #9ece6a"),
    "failed": ("✗", "bold #f7768e"),
    "timed_out": ("✗", "bold #f7768e"),
    "cancelled": ("■", "#bb9af7"),
    "superseded": ("↷", "dim"),
}
VERDICT_STYLES = {
    "qualified": "bold #9ece6a",
    "unqualified": "bold #e0af68",
    "matched": "#9ece6a",
    "mismatched, fix required": "bold #f7768e",
    "not assessed": "#a9b1d6",
}


def status_text(status: str) -> Text:
    symbol, style = STATUS_STYLES.get(status, ("·", ""))
    return Text(f"{symbol} {status.replace('_', ' ')}", style=style)


def verdict_text(verdict: str) -> Text:
    style = VERDICT_STYLES.get(verdict, "")
    if verdict.startswith("met"):
        style = "#9ece6a"
    elif verdict.startswith("not met"):
        style = "bold #f7768e"
    return Text(verdict, style=style)


class SelectableTable(DataTable[Text | str]):
    """A row table that keeps the highlighted row's key across refreshes."""

    def __init__(self, *, table_id: str) -> None:
        super().__init__(id=table_id, cursor_type="row", zebra_stripes=True)

    def selected_key(self) -> str | None:
        if self.row_count == 0:
            return None
        row_key, _column_key = self.coordinate_to_cell_key(self.cursor_coordinate)
        return row_key.value

    def replace_rows(self, rows: list[tuple[str, list[Text | str]]]) -> None:
        keep = self.selected_key()
        self.clear()
        for key, cells in rows:
            self.add_row(*cells, key=key)
        keys = [key for key, _cells in rows]
        if keep in keys:
            self.move_cursor(row=keys.index(keep))


class QueueView(Vertical):
    def __init__(self) -> None:
        super().__init__()
        self._rows: tuple[JobRow, ...] = ()

    def compose(self) -> ComposeResult:
        yield SelectableTable(table_id="queue-table")
        yield Static(id="job-detail", classes="detail")

    @on(DataTable.RowHighlighted)
    def highlighted(self) -> None:
        self.show_detail(self._rows)

    def on_mount(self) -> None:
        self.query_one(SelectableTable).add_columns("Status", "Job", "Plan", "Cells", "Stop")

    def show(self, rows: tuple[JobRow, ...]) -> None:
        self._rows = rows
        table = self.query_one(SelectableTable)
        table.replace_rows(
            [
                (
                    row.job_id,
                    [
                        status_text(row.status),
                        row.job_id,
                        row.plan_id,
                        row.cell_summary,
                        Text("requested", style="bold #bb9af7") if row.stop_requested else "",
                    ],
                )
                for row in rows
            ]
        )
        self.show_detail(rows)

    def show_detail(self, rows: tuple[JobRow, ...]) -> None:
        selected = self.query_one(SelectableTable).selected_key()
        job = next((row for row in rows if row.job_id == selected), None)
        detail = self.query_one("#job-detail", Static)
        if job is None:
            detail.update(Text("The queue is empty. Press a to append a job.", style="dim"))
            return
        text = Text()
        text.append(f"{job.job_id}", style="bold")
        text.append(f"  plan {job.plan_path}\n", style="dim")
        for cell in job.cells:
            text.append_text(status_text(cell.status))
            text.append(f"  {cell.cell_id}")
            if cell.attempt_id is not None:
                text.append(f"  {cell.attempt_id}", style="dim")
            text.append("\n")
        detail.update(text)


class RunningView(Vertical):
    def compose(self) -> ComposeResult:
        yield SelectableTable(table_id="running-table")
        yield Static(id="running-note", classes="detail")

    def on_mount(self) -> None:
        self.query_one(SelectableTable).add_columns(
            "State", "Job", "Plan", "Cell", "Terminal cells", "Runner", "Stop"
        )

    def show(self, rows: tuple[RunningRow, ...], stream_live: bool) -> None:
        self.query_one(SelectableTable).replace_rows(
            [
                (
                    f"{row.job_id}/{row.cell_id}",
                    [
                        status_text(row.execution_state),
                        row.job_id,
                        row.plan_id,
                        row.cell_id,
                        f"{row.finished_cells} of {row.total_cells}",
                        "holds the lock" if row.runner_active else "no runner",
                        Text("requested", style="bold #bb9af7") if row.stop_requested else "",
                    ],
                )
                for row in rows
            ]
        )
        note = Text()
        if not stream_live:
            note.append("Stream not live: these are the last observations.\n")
        elif not rows:
            note.append("Nothing is reported running.\n")
        note.append(
            "The harness reports claimed cells until the attempt ends. Terminal counts are "
            "observed dispositions, not within-attempt progress; warmup, pairs, samples and "
            "the current phase are not reported.",
            style="dim",
        )
        self.query_one("#running-note", Static).update(note)


class ResultsView(Vertical):
    def __init__(self) -> None:
        super().__init__()
        self._rows: tuple[ResultRow, ...] = ()

    @on(DataTable.RowHighlighted)
    def highlighted(self) -> None:
        self.show_detail(self._rows)

    def compose(self) -> ComposeResult:
        yield Select[str]([], prompt="Choose a job", id="results-job")
        yield Static(id="results-headline", classes="headline")
        yield SelectableTable(table_id="results-table")
        yield VerticalScroll(Static(id="result-detail"), BarChartView(), classes="detail")

    def on_mount(self) -> None:
        self.query_one(SelectableTable).add_columns(
            "Cell",
            "Qualification",
            "Repeatability",
            "Precision vs limit",
            "Training numerics",
            "Median step",
        )
        self.show_message(
            "Press r to load results. Loading runs `report --json`, which first "
            "re-verifies every complete result bundle."
        )

    def show_message(self, message: str) -> None:
        self._rows = ()
        self.query_one("#results-headline", Static).update(Text(message, style="dim"))
        self.query_one(SelectableTable).replace_rows([])
        self.query_one("#result-detail", Static).update("")
        self.query_one(BarChartView).display = False

    def show(self, summary: ReportSummary) -> None:
        self._rows = summary.rows
        headline = Text()
        headline.append("Verdict  ", style="bold")
        headline.append(summary.headline, style="bold #e0af68")
        headline.append(f"\nRoute    {summary.route}", style="dim")
        self.query_one("#results-headline", Static).update(headline)
        self.query_one(SelectableTable).replace_rows(
            [
                (
                    row.cell_id,
                    [
                        Text(row.cell_id, style="bold"),
                        verdict_text(row.qualification),
                        verdict_text(row.repeatability),
                        verdict_text(row.precision),
                        row.numerics,
                        row.median_step,
                    ],
                )
                for row in summary.rows
            ]
        )
        self.show_detail(summary.rows)

    def show_detail(self, rows: tuple[ResultRow, ...]) -> None:
        selected = self.query_one(SelectableTable).selected_key()
        row = next((candidate for candidate in rows if candidate.cell_id == selected), None)
        if row is None:
            return
        text = Text()
        text.append(f"{row.cell_id}", style="bold")
        text.append(f"  job {row.job_id}\n", style="dim")
        text.append(f"Numerics: {row.numerics_label}\n")
        text.append("Reasons given by the harness:\n")
        for reason, code in zip(row.reasons, row.reason_codes, strict=True):
            text.append(f"  • {reason}", style="#e0af68")
            text.append(f"  ({code})\n", style="dim")
        text.append(
            f"Median step {row.median_step}: {row.scope}; diagnostic, not publishable.", style="dim"
        )
        self.query_one("#result-detail", Static).update(text)
        self.query_one(BarChartView).show(row.chart)


class ReadinessView(Vertical):
    def __init__(self) -> None:
        super().__init__()
        self._warnings: tuple[ReadinessWarning, ...] = ()

    def compose(self) -> ComposeResult:
        yield Static(id="readiness-note", classes="headline")
        yield SelectableTable(table_id="warnings-table")
        yield Static(id="warning-detail", classes="detail")
        yield SelectableTable(table_id="observations-table")

    def on_mount(self) -> None:
        self.query_one("#warnings-table", SelectableTable).add_columns(
            "Severity", "Condition", "Observed", "Threshold"
        )
        self.query_one("#observations-table", SelectableTable).add_columns("Observation", "Value")

    @on(DataTable.RowHighlighted, "#warnings-table")
    def highlighted(self) -> None:
        key = self.query_one("#warnings-table", SelectableTable).selected_key()
        detail = Text()
        for index, warning in enumerate(self._warnings):
            if key == f"{index}-{warning.category}":
                detail.append(f"Source {warning.source}", style="dim")
                detail.append(f" · effect {warning.effect}", style="dim")
        self.query_one("#warning-detail", Static).update(detail)

    def show(self, report: ReadinessReport | None, received: str) -> None:
        note = Text()
        if report is None:
            note.append("Readiness not observed yet.", style="dim")
        else:
            note.append(f"Observed {received} (client clock). ", style="bold")
            note.append(
                f"These are {DEVELOPMENT_ONLY}: whether a condition disqualifies a "
                "measurement is decided by MEAS-001 fitness in the harness.",
                style="dim",
            )
        self.query_one("#readiness-note", Static).update(note)
        self._warnings = report.warnings if report is not None else ()
        self.query_one("#warnings-table", SelectableTable).replace_rows(
            [
                (
                    f"{index}-{warning.category}",
                    [
                        Text(
                            warning.severity,
                            style="bold #e0af68" if warning.severity == "warning" else "#a9b1d6",
                        ),
                        category_name(warning.category),
                        observed_text(warning),
                        warning.threshold,
                    ],
                )
                for index, warning in enumerate(self._warnings)
            ]
        )
        self.query_one("#observations-table", SelectableTable).replace_rows(
            [(label, [label, value]) for label, value in observation_lines(report)]
            if report is not None
            else []
        )
