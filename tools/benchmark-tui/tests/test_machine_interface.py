"""Reading the harness's recorded `--json` envelopes into typed values."""

from __future__ import annotations

import json

import pytest
from kamerton_benchmark_tui.machine_interface.envelope import (
    CommandOutput,
    HarnessCommandError,
    read_envelope,
)
from kamerton_benchmark_tui.machine_interface.fields import Fields, HarnessProtocolError
from kamerton_benchmark_tui.machine_interface.plan import read_plan
from kamerton_benchmark_tui.machine_interface.queue import (
    read_queue_add,
    read_queue_control,
    read_queue_list,
)
from kamerton_benchmark_tui.machine_interface.readiness import read_readiness
from kamerton_benchmark_tui.machine_interface.results import (
    MeasurementReport,
    UnrenderedReport,
    read_report,
)
from recorded_harness import (
    FIXTURES,
    RECORDED_LOGICAL_CPUS,
    REVISION_PAUSED,
    REVISION_THREE_QUEUED,
    recorded_output,
)


def test_should_read_every_job_and_cell_when_the_queue_lists_three_jobs() -> None:
    # Given:
    output = recorded_output("queue-list-three-queued.json")

    # When:
    snapshot = read_queue_list(read_envelope(output, "queue.list"))

    # Then:
    assert snapshot.revision == REVISION_THREE_QUEUED
    assert not snapshot.dispatch_paused
    assert [job.plan_id for job in snapshot.jobs] == [
        "dotnet-educational-forward",
        "dotnet-optimized-ordinary-train",
        "dotnet-optimized-forward",
    ]
    assert all(
        cell.state == "queued" and cell.attempt_id is None for cell in snapshot.jobs[0].cells
    )


def test_should_report_paused_dispatch_when_the_queue_was_paused() -> None:
    # Given:
    output = recorded_output("queue-list-paused.json")

    # When:
    snapshot = read_queue_list(read_envelope(output, "queue.list"))

    # Then:
    assert snapshot.dispatch_paused
    assert snapshot.revision == REVISION_PAUSED


def test_should_keep_a_finished_cell_running_with_its_attempt_when_the_queue_lists_it() -> None:
    # Given:
    output = recorded_output("queue-list-finished.json")

    # When:
    first_job = read_queue_list(read_envelope(output, "queue.list")).jobs[0]

    # Then:
    assert first_job.stop_requested
    assert first_job.cells[0].state == "running"
    assert first_job.cells[0].attempt_id is not None


@pytest.mark.parametrize(
    ("fixture", "command", "operation"),
    [
        pytest.param("queue-pause.json", "queue.pause", "pause", id="pause"),
        pytest.param("queue-resume.json", "queue.resume", "resume", id="resume"),
        pytest.param("queue-cancel.json", "queue.cancel", "cancel", id="cancel"),
        pytest.param("queue-remove.json", "queue.remove", "remove", id="remove"),
    ],
)
def test_should_read_the_receipt_when_a_queue_control_succeeds(
    fixture: str, command: str, operation: str
) -> None:
    # Given:
    output = recorded_output(fixture)

    # When:
    receipt = read_queue_control(read_envelope(output, command))

    # Then:
    assert receipt.operation == operation
    assert receipt.changed
    assert receipt.resulting_revision >= 1


def test_should_read_the_new_job_when_queue_add_succeeds() -> None:
    # Given:
    output = recorded_output("queue-add-educational.json")

    # When:
    receipt = read_queue_add(read_envelope(output, "queue.add"))

    # Then:
    assert receipt.operation == "add"
    assert receipt.job_id is not None
    assert receipt.job_id.startswith("job-")
    assert receipt.resulting_revision == 1


@pytest.mark.parametrize(
    ("fixture", "command", "code"),
    [
        pytest.param("error-stale-revision.json", "queue.add", "BENCH_QUEUE_REVISION", id="stale"),
        pytest.param("error-remove-running.json", "queue.remove", "BENCH_RUNNER_ACTIVE", id="busy"),
        pytest.param("error-plan-missing.json", "plan", "BENCH_PLAN_PATH", id="plan"),
        pytest.param("error-results-empty.json", "report", "BENCH_RESULTS_EMPTY", id="results"),
    ],
)
def test_should_raise_the_harness_code_when_the_envelope_is_an_error(
    fixture: str, command: str, code: str
) -> None:
    # Given:
    output = recorded_output(fixture)

    # When:
    with pytest.raises(HarnessCommandError) as raised:
        read_envelope(output, command)

    # Then:
    assert raised.value.code == code
    assert raised.value.message


def test_should_refuse_the_envelope_when_it_carries_an_unsupported_version() -> None:
    # Given:
    output = recorded_output("unsupported-queue-pause.json")

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        read_envelope(output, "queue.pause")

    # Then:
    assert "kamerton.benchmark-command-envelope/v999" in str(raised.value)


def test_should_name_the_error_output_when_the_harness_prints_no_json() -> None:
    # Given:
    output = CommandOutput(1, b"", b"ModuleNotFoundError: No module named 'kamerton_benchmark'\n")

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        read_envelope(output, "queue.list")

    # Then:
    assert "ModuleNotFoundError" in str(raised.value)


def test_should_refuse_the_envelope_when_it_answers_another_command() -> None:
    # Given:
    output = recorded_output("queue-pause.json")

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        read_envelope(output, "queue.resume")

    # Then:
    assert "queue.pause" in str(raised.value)


def test_should_read_cells_and_memory_hints_when_a_plan_is_previewed() -> None:
    # Given:
    output = recorded_output("plan-educational.json")

    # When:
    preview = read_plan(read_envelope(output, "plan"))

    # Then:
    assert preview.plan_id == "dotnet-educational-forward"
    assert [(cell.engine_id, cell.operation) for cell in preview.cells] == [
        ("dotnet_educational", "forward")
    ]
    assert preview.cells[0].estimated_memory_bytes > 0


def test_should_read_warnings_and_observations_when_readiness_is_observed() -> None:
    # Given:
    output = recorded_output("readiness-host.json")

    # When:
    report = read_readiness(read_envelope(output, "readiness"))

    # Then:
    categories = {warning.category: warning.severity for warning in report.warnings}
    recorded = json.loads(output.standard_output)["data"]
    assert categories == {row["category"]: row["severity"] for row in recorded["warnings"]}
    assert report.mains_status == recorded["observations"]["mains"]["status"]
    assert report.logical_cpu_count == RECORDED_LOGICAL_CPUS


def test_should_refuse_readiness_when_it_claims_benchmark_fitness() -> None:
    # Given: the recorded readiness, mutated to claim the fitness verdict it never makes
    document = json.loads((FIXTURES / "readiness-host.json").read_text())["data"]
    document["benchmark_fitness_claim"] = "qualified"

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        read_readiness(Fields(document, "readiness"))

    # Then:
    assert "benchmark_fitness_claim" in str(raised.value)


def test_should_read_verdicts_for_every_cell_when_the_report_is_a_measurement_report() -> None:
    # Given:
    output = recorded_output("report-assembled.json")

    # When:
    report = read_report(read_envelope(output, "report"))

    # Then:
    assert isinstance(report, MeasurementReport)
    assert report.measurement_claim == "none"
    assert not report.publication_eligible
    assert [cell.qualification for cell in report.cells] == ["unqualified"] * 3
    precision_not_met, repeatable, mismatched = report.cells
    assert precision_not_met.precision is not None
    assert not precision_not_met.precision.satisfied
    assert "precision_not_satisfied" in precision_not_met.reasons
    assert repeatable.repeatability is not None
    assert repeatable.repeatability.status == "matched"
    assert mismatched.precision is None
    assert mismatched.repeatability is not None
    assert mismatched.repeatability.fix_required


def test_should_leave_a_report_unrendered_when_it_is_an_orchestration_campaign() -> None:
    # Given: the dispatch rule only reads `schema` when a report has no `kind`
    document = {"schema": "kamerton.benchmark-campaign-report/v1"}

    # When:
    report = read_report(Fields(document, "report"))

    # Then:
    assert report == UnrenderedReport("kamerton.benchmark-campaign-report/v1")
