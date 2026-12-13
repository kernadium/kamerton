"""Display rows built only from what the recorded machine interface reported."""

from __future__ import annotations

from dataclasses import replace

import pytest
from kamerton_benchmark_tui.machine_interface.envelope import read_envelope
from kamerton_benchmark_tui.machine_interface.events import WatchSnapshot, WatchSnapshotAssembler
from kamerton_benchmark_tui.machine_interface.queue import QueueSnapshot, read_queue_list
from kamerton_benchmark_tui.machine_interface.readiness import (
    ReadinessReport,
    ReadinessWarning,
    read_readiness,
)
from kamerton_benchmark_tui.machine_interface.results import MeasurementReport, read_report
from kamerton_benchmark_tui.presentation.charts import pair_estimate_chart
from kamerton_benchmark_tui.presentation.numbers import format_nanoseconds
from kamerton_benchmark_tui.presentation.queue_rows import job_rows, job_status, running_rows
from kamerton_benchmark_tui.presentation.readiness_lines import readiness_banner
from kamerton_benchmark_tui.presentation.result_rows import summarize_report
from recorded_harness import fixture_lines, recorded_output


def queue(name: str) -> QueueSnapshot:
    return read_queue_list(read_envelope(recorded_output(name), "queue.list"))


def watch(name: str) -> WatchSnapshot:
    assembler = WatchSnapshotAssembler()
    snapshots = [assembler.feed(line) for line in fixture_lines(name)]
    return [snapshot for snapshot in snapshots if snapshot is not None][-1]


def statuses(queue_name: str, watch_name: str | None) -> dict[str, str]:
    snapshot = watch(watch_name) if watch_name else None
    return {row.plan_id: row.status for row in job_rows(queue(queue_name), snapshot)}


def test_should_label_the_claimed_job_running_when_the_stream_reports_its_runner() -> None:
    # Given:
    queue_name, watch_name = "queue-list-running.json", "watch-running.jsonl"

    # When:
    labels = statuses(queue_name, watch_name)

    # Then:
    assert labels == {
        "dotnet-educational-forward": "running",
        "dotnet-optimized-ordinary-train": "queued",
        "dotnet-optimized-forward": "queued",
    }


def test_should_label_the_job_interrupted_when_no_runner_holds_the_lock() -> None:
    # Given:
    queue_name, watch_name = "queue-list-interrupted.json", "watch-interrupted.jsonl"

    # When:
    labels = statuses(queue_name, watch_name)

    # Then:
    assert labels["dotnet-educational-forward"] == "interrupted"


def test_should_label_finished_jobs_by_their_attempt_disposition_when_attempts_ended() -> None:
    # Given:
    queue_name, watch_name = "queue-list-finished.json", "watch-finished.jsonl"

    # When:
    rows = {row.plan_id: row for row in job_rows(queue(queue_name), watch(watch_name))}

    # Then:
    assert rows["dotnet-educational-forward"].status == "cancelled"
    assert rows["dotnet-optimized-forward"].status == "failed"
    assert rows["dotnet-optimized-ordinary-train"].removable
    assert not rows["dotnet-educational-forward"].stoppable
    assert rows["dotnet-educational-forward"].stop_requested


def test_should_label_a_claimed_cell_started_when_the_stream_has_not_described_it() -> None:
    # Given:
    queue_name = "queue-list-running.json"

    # When:
    labels = statuses(queue_name, None)

    # Then:
    assert labels["dotnet-educational-forward"] == "started"


@pytest.mark.parametrize(
    ("cell_statuses", "expected"),
    [
        pytest.param(("succeeded", "queued"), "partly run", id="partly-run"),
        pytest.param(("succeeded", "failed"), "failed", id="any-failure"),
        pytest.param(("succeeded", "succeeded"), "succeeded", id="all-succeeded"),
        pytest.param(("queued", "running"), "running", id="running-first"),
    ],
)
def test_should_summarize_cells_into_one_job_label_when_cells_differ(
    cell_statuses: tuple[str, ...], expected: str
) -> None:
    # Given:
    given = cell_statuses

    # When:
    label = job_status(given)

    # Then:
    assert label == expected


def test_should_count_finished_cells_of_the_job_when_a_cell_runs() -> None:
    # Given:
    queue_name, watch_name = "queue-list-running.json", "watch-running.jsonl"

    # When:
    rows = running_rows(queue(queue_name), watch(watch_name))

    # Then:
    assert len(rows) == 1
    assert rows[0].plan_id == "dotnet-educational-forward"
    assert (rows[0].finished_cells, rows[0].total_cells) == (0, 1)
    assert rows[0].runner_active


def test_should_put_verdicts_first_and_keep_numbers_diagnostic_when_summarizing_results() -> None:
    # Given:
    report = read_report(read_envelope(recorded_output("report-assembled.json"), "report"))
    assert isinstance(report, MeasurementReport)

    # When:
    summary = summarize_report(report)

    # Then:
    assert summary.headline == "unqualified · measurement claim: none · not publishable"
    not_met, repeatable, mismatched = summary.rows
    assert not_met.precision == "not met · 0.113 vs 0.10"
    assert not_met.median_step == "2.65 s"
    assert repeatable.precision == "met · 0.04 vs 0.10"
    assert repeatable.repeatability == "matched"
    assert mismatched.repeatability == "mismatched, fix required"
    assert mismatched.precision == "not evaluated"
    assert "warmup stability not observed" in mismatched.reasons


@pytest.mark.parametrize(
    ("nanoseconds", "expected"),
    [
        pytest.param("2650000000", "2.65 s", id="seconds"),
        pytest.param("250000000", "250 ms", id="milliseconds"),
        pytest.param("1500", "1.5 µs", id="microseconds"),
        pytest.param("12", "12 ns", id="nanoseconds"),
        pytest.param("-2500000", "-2.5 ms", id="negative-estimate"),
    ],
)
def test_should_rescale_nanoseconds_for_reading_when_formatting_a_step(
    nanoseconds: str, expected: str
) -> None:
    # Given:
    value = nanoseconds

    # When:
    text = format_nanoseconds(value)

    # Then:
    assert text == expected


def test_should_name_each_warning_with_units_when_readiness_reports_warnings() -> None:
    # Given:
    recorded = read_readiness(read_envelope(recorded_output("readiness-host.json"), "readiness"))
    report = replace(
        recorded,
        warnings=(
            ReadinessWarning(
                "external_load", "warning", "17090", "1500", "fixture", "development_warning_only"
            ),
            ReadinessWarning(
                "temperature", "warning", "84000", "80000", "fixture", "development_warning_only"
            ),
        ),
    )

    # When:
    banner = readiness_banner(report)

    # Then:
    assert banner.level == "warning"
    assert banner.text.startswith("2 readiness warnings: external load 17.09; temperature 84.0 °C")
    assert "not a fitness verdict" in banner.text


def test_should_show_ready_when_readiness_has_only_information() -> None:
    # Given:
    recorded = read_readiness(read_envelope(recorded_output("readiness-host.json"), "readiness"))
    information = tuple(
        warning for warning in recorded.warnings if warning.severity == "information"
    )
    report = ReadinessReport(
        information,
        recorded.mains_status,
        recorded.load_average_milli,
        recorded.maximum_millicelsius,
        recorded.available_memory_bytes,
        recorded.memory_status,
        recorded.competing_clients,
        recorded.logical_cpu_count,
    )

    # When:
    banner = readiness_banner(report)

    # Then:
    assert banner.level == "clear"


def test_should_chart_each_pair_estimate_on_a_zero_baseline_when_a_cell_has_several() -> None:
    # Given:
    report = read_report(read_envelope(recorded_output("report-assembled.json"), "report"))
    assert isinstance(report, MeasurementReport)

    # When:
    chart = pair_estimate_chart(report.cells[0])

    # Then:
    assert chart is not None
    assert chart.unit == "s"
    assert chart.values == (2.5, 2.8)
    assert chart.value_texts == ("2.5 s", "2.8 s")
    assert chart.reference_text == "median 2.65 s"


@pytest.mark.parametrize(
    ("estimates", "reason"),
    [
        pytest.param((), "no pairs", id="no-pairs"),
        pytest.param(("2500000000",), "one bar is not a chart", id="one-pair"),
        pytest.param(("2500000000", "-100"), "zero baseline cannot show it", id="negative"),
    ],
)
def test_should_draw_no_chart_when_the_estimates_cannot_be_charted_honestly(
    estimates: tuple[str, ...], reason: str
) -> None:
    # Given:
    report = read_report(read_envelope(recorded_output("report-assembled.json"), "report"))
    assert isinstance(report, MeasurementReport)
    cell = replace(report.cells[0], pair_estimates_ns=estimates)

    # When:
    chart = pair_estimate_chart(cell)

    # Then:
    assert chart is None, reason
