"""One job's verified report remains readable when other jobs have different bindings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object

from result_discovery.test_result_discovery import (
    _break,
    _error,
    _place,
    _state_root,
)
from result_discovery.test_result_discovery import (
    measured_bundle as measured_bundle_fixture,
)
from result_discovery.test_result_discovery import (
    two_cell_bundles as two_cell_bundles_fixture,
)

measured_bundle = measured_bundle_fixture
two_cell_bundles = two_cell_bundles_fixture


def read_job(
    state: Path, job: str, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[int, JsonObject]:
    status = main(
        [
            "report",
            "--job-id",
            job,
            "--repository-root",
            str(state.parents[2]),
            "--state-root",
            str(state),
            "--json",
            *extra,
        ]
    )
    return status, require_object(json.loads(capsys.readouterr().out), "envelope")


def test_should_report_each_job_separately_when_complete_jobs_have_incompatible_bindings(
    measured_bundle: Path,
    two_cell_bundles: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: independently produced fake-worker bundles from two different jobs.
    state = _state_root(tmp_path)
    first = _place(measured_bundle, state)
    second = [_place(bundle, state) for bundle in two_cell_bundles]
    first_job, second_job = first.parents[1].name, second[0].parents[1].name
    assert first_job != second_job

    # When: each job is read through the public command, with the other still present.
    first_status, first_envelope = read_job(state, first_job, capsys)
    second_status, second_envelope = read_job(state, second_job, capsys)

    # Then: neither report merges the other job's cells.
    assert first_status == second_status == 0
    first_data = require_object(first_envelope["data"], "first report")
    second_data = require_object(second_envelope["data"], "second report")
    assert len(require_array(first_data["cell_reports"], "first cells")) == 1
    assert len(require_array(second_data["cell_reports"], "second cells")) == len(second)


@pytest.mark.parametrize(
    "selected_fails",
    [pytest.param(False, id="unselected-failure"), pytest.param(True, id="selected-failure")],
)
def test_should_verify_only_selected_results_when_another_job_has_a_rejected_bundle(
    measured_bundle: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    selected_fails: bool,
) -> None:
    # Given: one rejected bundle, either within or outside the selected job.
    state = _state_root(tmp_path)
    complete = _place(measured_bundle, state)
    rejected = (
        complete if selected_fails else _place(measured_bundle, state, job_directory="job-other")
    )
    _break(rejected, "grown-artifact")

    # When: only the original job is requested.
    status, envelope = read_job(state, complete.parents[1].name, capsys)

    # Then: a selected failure is never hidden, but unrelated failures are out of scope.
    assert status == int(selected_fails)
    if selected_fails:
        assert _error(envelope)["code"] == "BENCH_RESULTS_UNVERIFIED"
    else:
        assert envelope["status"] == "success"


@pytest.mark.parametrize(
    ("job", "extra", "code"),
    [
        pytest.param("job-absent", [], "BENCH_RESULTS_EMPTY", id="missing-job"),
        pytest.param("../results", [], "BENCH_RESULTS_EMPTY", id="not-a-path"),
        pytest.param("job-any", ["--bundle", "."], "BENCH_ARGUMENTS", id="ambiguous-selector"),
    ],
)
def test_should_refuse_the_report_when_the_job_selector_has_no_unambiguous_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    job: str,
    extra: list[str],
    code: str,
) -> None:
    # Given: a fresh state root and an invalid or empty selection.
    state = _state_root(tmp_path)

    # When: the public report command is invoked.
    status, envelope = read_job(state, job, capsys, *extra)

    # Then: it returns the specific structured refusal, not another job's report.
    assert status == 1
    assert _error(envelope)["code"] == code


def test_should_refuse_the_selection_when_a_bundle_is_placed_under_another_job_directory(
    measured_bundle: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: authentic bundle bytes copied under a misleading job directory.
    state = _state_root(tmp_path)
    _place(measured_bundle, state, job_directory="job-misnamed")

    # When: the directory's name is requested as if it were the authenticated job identity.
    status, envelope = read_job(state, "job-misnamed", capsys)

    # Then: directory filtering cannot relabel another job's valid result.
    assert status == 1
    assert _error(envelope)["code"] == "BENCH_RESULTS_JOB_ID"
