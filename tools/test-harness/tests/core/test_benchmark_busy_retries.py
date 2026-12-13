"""Busy-machine retries of `bench run --retry-when-busy`: at most three attempts per job."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import (
    FakeRepository,
    command_environment,
    create_fake_repository,
    queue_revision,
)
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.measurement_cpu import _window
from kamerton_benchmark.measurement.measurement_execution import (
    CellAttempt,
    CellWork,
    run_measurement_cell,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results import execution
from kamerton_benchmark.results.busy_retries import (
    BUSY_ATTEMPT_LIMIT,
    MACHINE_BUSY,
    QUIET_WAIT_LIMIT_SECONDS,
    is_busy_refusal,
    recorded_failure,
    run_with_busy_retries,
    wait_for_quiet_host,
    window_is_quiet,
)
from kamerton_benchmark.storage.store import FileStore

_LOCKED = BenchmarkError("BENCH_MEASUREMENT_LOCK", "shared execution resource is locked")
_CPU_BUSY = BenchmarkError("BENCH_MEAS_FITNESS", "cpu_busy_exceeded")
_TEN_SECONDS_NS = 10_000_000_000
# The name through which a job's attempt measures each cell; the harness's own CPU check refuses
# a busy machine inside that call, after the attempt has claimed the cell.
_CELL_MEASUREMENT = "kamerton_benchmark.results.execution.run_measurement_cell"


def _attempts(outcomes: list[BenchmarkError | str]) -> tuple[Callable[[int], str], list[int]]:
    """A job whose attempts end with the given outcomes, in order, recording each attempt."""
    called: list[int] = []
    remaining: Iterator[BenchmarkError | str] = iter(outcomes)

    def run_once(attempt: int) -> str:
        called.append(attempt)
        outcome = next(remaining)
        if isinstance(outcome, BenchmarkError):
            raise outcome
        return outcome

    return run_once, called


def _waits(answers: list[bool]) -> tuple[Callable[[], bool], list[bool]]:
    used: list[bool] = []
    remaining = iter(answers)

    def wait_quiet() -> bool:
        used.append(answer := next(remaining))
        return answer

    return wait_quiet, used


def test_should_run_once_without_waiting_when_the_first_attempt_succeeds() -> None:
    # Given: a job whose first attempt succeeds
    run_once, called = _attempts(["done"])
    wait_quiet, waited = _waits([])
    records: list[JsonObject] = []
    # When: it runs with busy retries
    result = run_with_busy_retries("job-a", run_once, wait_quiet, records.append)
    # Then: one attempt, no wait, nothing recorded
    assert (result, called, waited, records) == ("done", [1], [], [])


def test_should_wait_and_run_again_when_the_machine_was_only_busy() -> None:
    # Given: a job refused by the busy CPU check, then by the held lock, then successful
    run_once, called = _attempts([_CPU_BUSY, _LOCKED, "done"])
    wait_quiet, waited = _waits([True, True])
    records: list[JsonObject] = []
    # When: it runs with busy retries
    result = run_with_busy_retries("job-a", run_once, wait_quiet, records.append)
    # Then: each busy failure is recorded, and a quiet wait precedes each further attempt
    assert (result, called, waited) == ("done", [1, 2, 3], [True, True])
    assert [
        (record["job_id"], record["attempt"], record["error_code"], record["reason"])
        for record in records
    ] == [
        ("job-a", 1, "BENCH_MEAS_FITNESS", "cpu_busy_exceeded"),
        ("job-a", 2, "BENCH_MEASUREMENT_LOCK", "shared execution resource is locked"),
    ]
    assert all(isinstance(record["utc"], str) for record in records)


def test_should_stop_the_run_when_every_attempt_meets_a_busy_machine() -> None:
    # Given: a job that meets a busy machine at every attempt
    run_once, called = _attempts([_CPU_BUSY] * BUSY_ATTEMPT_LIMIT)
    wait_quiet, _waited = _waits([True] * (BUSY_ATTEMPT_LIMIT - 1))
    records: list[JsonObject] = []
    # When: it runs with busy retries
    with pytest.raises(BenchmarkError, match="job-a") as stopped:
        run_with_busy_retries("job-a", run_once, wait_quiet, records.append)
    # Then: the run stops after the third busy failure, and all three are recorded
    assert stopped.value.code == MACHINE_BUSY
    assert called == [1, 2, 3] and [record["attempt"] for record in records] == [1, 2, 3]


def test_should_count_the_wait_as_a_busy_failure_when_no_quiet_host_comes_in_time() -> None:
    # Given: a busy first attempt, a quiet wait that runs out, then a quiet host
    run_once, called = _attempts([_CPU_BUSY, "done"])
    wait_quiet, _waited = _waits([False, True])
    records: list[JsonObject] = []
    # When: it runs with busy retries
    result = run_with_busy_retries("job-a", run_once, wait_quiet, records.append)
    # Then: the second attempt is spent on the wait, and the third runs the job
    assert (result, called) == ("done", [1, 3])
    assert [(record["attempt"], record["error_code"]) for record in records] == [
        (1, "BENCH_MEAS_FITNESS"),
        (2, MACHINE_BUSY),
    ]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            BenchmarkError("BENCH_MEAS_FITNESS", "cpu_busy_unassessable"), id="unassessable"
        ),
        pytest.param(BenchmarkError("BENCH_MEASUREMENT_LOCK", "lock mode differs"), id="lock-mode"),
        pytest.param(BenchmarkError("BENCH_JOB_FAILED", "engine failed"), id="engine"),
    ],
)
def test_should_raise_at_once_when_a_failure_is_not_a_busy_machine(error: BenchmarkError) -> None:
    # Given: a job whose first attempt fails for a real reason
    run_once, called = _attempts([error])
    records: list[JsonObject] = []
    # When: it runs with busy retries
    with pytest.raises(BenchmarkError) as raised:
        run_with_busy_retries("job-a", run_once, lambda: pytest.fail("waited"), records.append)
    # Then: the failure is raised at once, with no wait and no busy record
    assert raised.value is error and called == [1] and records == []


@pytest.mark.parametrize(
    ("error", "busy"),
    [
        pytest.param(_LOCKED, True, id="lock-held"),
        pytest.param(_CPU_BUSY, True, id="cpu-busy"),
        pytest.param(BenchmarkError("BENCH_MEAS_FITNESS", "power_policy"), False, id="other"),
    ],
)
def test_should_record_only_busy_refusals_as_machine_busy_when_an_attempt_fails(
    error: BenchmarkError, busy: bool
) -> None:
    # Given: one failed attempt's error
    # When: the error it is recorded with is chosen
    recorded = recorded_failure(error)
    # Then: only a busy refusal becomes BENCH_MACHINE_BUSY, with its message kept
    assert is_busy_refusal(error) is busy
    assert (recorded.code, str(recorded)) == ((MACHINE_BUSY if busy else error.code), str(error))


def test_should_need_three_quiet_windows_in_a_row_when_waiting_for_a_quiet_host() -> None:
    # Given: windows that are quiet, busy, then quiet three times
    windows = iter([True, False, True, True, True])
    # When: the run waits for a quiet host
    quiet = wait_for_quiet_host(lambda: next(windows), clock=lambda: 0.0)
    # Then: the busy window restarts the count, and the wait ends after the third quiet one
    assert quiet is True
    assert next(windows, None) is None


def test_should_give_up_when_no_quiet_host_comes_within_the_wait_limit() -> None:
    # Given: a host that stays busy while the clock passes the 30-minute limit
    ticks = iter([0.0, 600.0, 1200.0, float(QUIET_WAIT_LIMIT_SECONDS)])
    # When: the run waits for a quiet host
    quiet = wait_for_quiet_host(lambda: False, clock=lambda: next(ticks))
    # Then: the wait ends without a quiet host
    assert quiet is False


def _observed(busy: int, idle: int, *, elapsed_ns: int = _TEN_SECONDS_NS) -> JsonObject:
    start: JsonObject = {"monotonic_ns": "0", "proc_stat": "cpu 0 0 0 0 0 0 0 0", "utc": "start"}
    end: JsonObject = {
        "monotonic_ns": str(elapsed_ns),
        "proc_stat": f"cpu {busy} 0 0 {idle} 0 0 0 0",
        "utc": "end",
    }
    return _window(start, end)


@pytest.mark.parametrize(
    ("busy", "quiet"),
    [
        pytest.param(4, True, id="four-percent"),
        pytest.param(5, False, id="five-percent-is-not-under"),
        pytest.param(6, False, id="six-percent"),
    ],
)
def test_should_count_a_window_as_quiet_only_when_it_is_under_five_percent_busy(
    busy: int, quiet: bool
) -> None:
    # Given: one observed ten-second window with the given busy share of 100 ticks
    window = _observed(busy, 100 - busy)
    # When: the window is judged
    judged = window_is_quiet(window)
    # Then: it is quiet only strictly under five percent
    assert judged is quiet


def test_should_refuse_the_wait_when_a_window_cannot_be_assessed() -> None:
    # Given: a window shorter than ten seconds
    window = _observed(1, 99, elapsed_ns=_TEN_SECONDS_NS - 1)
    # When: the window is judged
    with pytest.raises(BenchmarkError) as refused:
        window_is_quiet(window)
    # Then: the wait refuses instead of counting it
    assert (refused.value.code, str(refused.value)) == (
        "BENCH_MEAS_FITNESS",
        "cpu_busy_unassessable",
    )


@pytest.mark.parametrize(
    ("status", "code", "resume_busy", "runnable"),
    [
        pytest.param("queued", None, False, True, id="queued"),
        pytest.param("failed", MACHINE_BUSY, True, True, id="busy-stop-resumes"),
        pytest.param("failed", MACHINE_BUSY, False, False, id="busy-stop-without-retries"),
        pytest.param("failed", "BENCH_MEAS_FITNESS", True, False, id="real-failure"),
        pytest.param("succeeded", None, True, False, id="finished"),
    ],
)
def test_should_resume_at_a_busy_stopped_job_only_when_busy_retries_are_on(
    status: str, code: str | None, resume_busy: bool, runnable: bool
) -> None:
    # Given: a queue job with its latest outcome
    job: JsonObject = {
        "cancel_requested": False,
        "error_code": code,
        "removed": False,
        "status": status,
    }
    # When: the run decides whether to select it
    selected = cli._runnable(job, resume_busy=resume_busy)
    # Then: it is selected exactly when it is queued, or stopped busy with retries on
    assert selected is runnable


def test_should_check_the_callers_revision_at_the_first_begun_attempt_when_a_lock_refused_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a measured job whose first attempt meets a held machine lock, then a free one
    held = iter([True, False])
    begun: list[bool] = []
    written: list[JsonObject] = []

    @contextmanager
    def lock(_path: Path) -> Iterator[JsonObject]:
        if next(held):
            raise _LOCKED
        yield {}

    def begin(*_arguments: object, first: bool) -> str:
        begun.append(first)
        return f"attempt-{len(begun)}"

    monkeypatch.setattr(cli, "machine_lock", lock)
    monkeypatch.setattr(cli, "is_measured_job", lambda _plan: True)
    monkeypatch.setattr(cli, "_begin_queued_attempt", begin)
    monkeypatch.setattr(cli, "run_job", lambda *_arguments, **_options: {"status": "succeeded"})
    monkeypatch.setattr(cli, "wait_for_quiet_host", lambda _window: True)
    arguments = SimpleNamespace(retry_when_busy=True, retry_abandoned=False)
    store = SimpleNamespace(
        create_directory=lambda relative: tmp_path / relative,
        create_once_json=lambda _path, record: written.append(record),
    )
    plan = SimpleNamespace(measurement_parameters={"lock_identity": str(tmp_path / "lock")})
    job = cli._Job({"job_id": "job-a"}, cast(Any, plan), "request", True)
    # When: the run handles the job with busy retries
    result = cli._QueuedRun(cast(Any, arguments), tmp_path, cast(Any, store)).with_busy_retries(job)
    # Then: the attempt that began checked the caller's revision; the refusal is recorded
    assert result == {"status": "succeeded"}
    assert begun == [True]
    assert [record["error_code"] for record in written] == ["BENCH_MEASUREMENT_LOCK"]


@pytest.mark.parametrize(
    ("ended", "retry_abandoned", "busy_retries", "allowed"),
    [
        pytest.param(None, True, False, True, id="stopped-with-retry-abandoned"),
        pytest.param(None, False, True, False, id="stopped-with-busy-retries-only"),
        pytest.param(MACHINE_BUSY, False, True, True, id="busy-ended-with-busy-retries"),
        pytest.param(MACHINE_BUSY, True, False, False, id="busy-ended-without-busy-retries"),
        pytest.param("BENCH_MEAS_FITNESS", True, True, False, id="real-failure"),
    ],
)
def test_should_take_a_cell_over_only_when_its_earlier_attempt_stopped_or_ended_busy_as_allowed(
    tmp_path: Path, ended: str | None, retry_abandoned: bool, busy_retries: bool, allowed: bool
) -> None:
    # Given: a real store where an earlier attempt claimed a cell that has no result, and either
    # left no terminal record (it was stopped) or ended with the given error code
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(fake.root / "build/benchmark")
    added, _ = store.add_job(
        load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
    )
    job = str(added["job_id"])
    earlier = store.begin_attempt(
        job, expected_revision=1, client_request_id="earlier", retry_abandoned=False
    )
    store.claim_cell(job, "cell-one", earlier, retry_abandoned=False, abandoned=lambda _: False)
    if ended is not None:
        execution.fail_attempt(store, job, earlier, BenchmarkError(ended, "message"), [])
    takeover = execution._Takeover(retry_abandoned=retry_abandoned, busy_retries=busy_retries)
    # When: a new attempt asks to take the cell over
    taken = takeover.allows(store, earlier, store.result_path(job, "cell-one"), {})
    store.close()
    # Then: a stopped attempt only with --retry-abandoned, a busy-ended one only with busy retries
    assert taken is allowed


def _bench(
    root: Path, capfd: pytest.CaptureFixture[str], *arguments: str
) -> tuple[int, JsonObject]:
    """One in-process benchmark command on the fake repository's store, and its JSON envelope."""
    actor = ("--actor", "operator") if arguments[0] in {"run", "queue"} else ()
    status = cli.main([*arguments, *actor, "--repository-root", os.fspath(root), "--json"])
    return status, require_object(json.loads(capfd.readouterr().out), "command envelope")


def _queue_job(fake: FakeRepository, capfd: pytest.CaptureFixture[str], revision: int) -> str:
    """Queue the fake measurement plan once more, as the queue's next revision."""
    plan = ("--plan", os.fspath(fake.plan))
    request = ("--expected-revision", str(revision), "--client-request-id", f"add-{revision}")
    _status, added = _bench(fake.root, capfd, "queue", "add", *plan, *request)
    return str(require_object(added["data"], "queue data")["job_id"])


def _queue_run(
    fake: FakeRepository, capfd: pytest.CaptureFixture[str], request_id: str
) -> tuple[int, JsonObject]:
    """`bench run --retry-when-busy` over the whole queue, at the queue's current revision."""
    revision = ("--expected-revision", str(queue_revision(fake.root)))
    request = ("--client-request-id", request_id)
    return _bench(fake.root, capfd, "run", "--retry-when-busy", *revision, *request)


def _run_requests(root: Path, prefix: str) -> list[tuple[object, object, int]]:
    """The queue's run requests whose client request id starts with prefix: job, request id and
    the queue revision each one began at (a request's resulting revision is that plus one)."""
    state = load_json(root / "build/benchmark/queue-state.json", "queue state", canonical=True)
    requests = [require_object(value, "request") for value in require_array(state["requests"], "")]
    return [
        (
            request["job_id"],
            request["client_request_id"],
            cast(int, request["resulting_revision"]) - 1,
        )
        for request in requests
        if str(request["client_request_id"]).startswith(prefix)
    ]


def test_should_stop_and_later_resume_at_the_busy_job_when_a_real_queue_run_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a real store with two queued jobs of the fake measurement repository. The first job's
    # cell meets the harness's own busy CPU refusal at every attempt, raised where the real check
    # raises it (inside the cell's measurement, after the attempt has claimed the cell), and each
    # wait for a quiet host ends at once.
    fake = create_measurement_repository(tmp_path)
    for name, value in command_environment(fake, block_second=False).items():
        if name.startswith(("FAKE_BENCH_", "KAMERTON_BENCHMARK_")) or name in {
            "PATH",
            "PYTHONPATH",
        }:
            monkeypatch.setenv(name, value)
    first, second = _queue_job(fake, capfd, 0), _queue_job(fake, capfd, 1)

    def busy_first_job(
        root: Path, store: FileStore, work: CellWork, expected: JsonObject, attempt: CellAttempt
    ) -> tuple[Path, bool]:
        if expected["job_id"] == first:
            raise _CPU_BUSY
        return run_measurement_cell(root, store, work, expected, attempt)

    waits: list[Callable[[], bool]] = []

    def quiet_at_once(window_is_quiet: Callable[[], bool]) -> bool:
        waits.append(window_is_quiet)
        return True

    monkeypatch.setattr(_CELL_MEASUREMENT, busy_first_job)
    monkeypatch.setattr(cli, "wait_for_quiet_host", quiet_at_once)
    caller_revision = queue_revision(fake.root)
    # When: bench run --retry-when-busy runs the queue; the selection is previewed without and with
    # the option; and once the machine is no longer busy, the same command runs again
    status, stopped = _queue_run(fake, capfd, "busy-run")
    records = sorted((fake.root / "build/benchmark/busy-failures").iterdir())
    plain = _bench(fake.root, capfd, "run", "--dry-run")[1]["data"]
    retrying = _bench(fake.root, capfd, "run", "--dry-run", "--retry-when-busy")[1]["data"]
    monkeypatch.setattr(_CELL_MEASUREMENT, run_measurement_cell)
    resumed_status, resumed = _queue_run(fake, capfd, "resume-run")
    # Then: the run stops with BENCH_MACHINE_BUSY after three attempts of the first job, and the
    # second job has no attempt
    error = require_object(require_array(stopped["errors"], "errors")[0], "error")
    assert (status, error["code"], first in str(error["message"])) == (1, MACHINE_BUSY, True)
    requests = _run_requests(fake.root, "busy-run")
    assert [(job, request) for job, request, _began in requests] == [
        (first, "busy-run-0"),
        (first, "busy-run-0-busy-2"),
        (first, "busy-run-0-busy-3"),
    ]
    assert len(waits) == BUSY_ATTEMPT_LIMIT - 1
    # attempt 1 began at the caller's revision, attempts 2 and 3 at the queue's own later ones; one
    # record per busy failure, named by the run's request id and the attempt
    began = [revision for _job, _request, revision in requests]
    assert began[0] == caller_revision < began[1] < began[2]
    assert [path.name for path in records] == [
        f"busy-run-0.attempt-{attempt}.json" for attempt in (1, 2, 3)
    ]
    assert [
        (record["job_id"], record["attempt"], record["error_code"], record["reason"])
        for record in (json.loads(path.read_bytes()) for path in records)
    ] == [(first, attempt, "BENCH_MEAS_FITNESS", "cpu_busy_exceeded") for attempt in (1, 2, 3)]
    # only a run with the option selects the stopped job again, before the later one; the resumed
    # run takes the first job's cell over on the same queue job, and both jobs finish
    selections = [require_object(preview, "preview")["job_ids"] for preview in (plain, retrying)]
    assert selections == [[second], [first, second]]
    attempts = require_array(require_object(resumed["data"], "run data")["attempts"], "attempts")
    outcomes = [require_object(attempt, "attempt") for attempt in attempts]
    assert resumed_status == 0
    assert [(outcome["job_id"], outcome["status"]) for outcome in outcomes] == [
        (first, "succeeded"),
        (second, "succeeded"),
    ]
