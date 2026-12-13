"""CAS controls and JSONL projections, with genuine worker cancellation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path

import pytest
from benchmark_support import (
    LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    FakeRepository,
    benchmark_command,
    command_environment,
    complete_bundle,
    create_fake_repository,
    queue_cell_attempt,
    queue_fake_job,
    queue_revision,
    run_benchmark_command,
    wait_for_path,
)
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
)
from kamerton_benchmark.machine.readiness import measurement_lock
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.queue_control import control_queue
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore

_PAUSED_REVISION = 2
_RESUMED_REVISION = 3
_REQUEST_COUNT_AFTER_RESUMED_DISPATCH = 4


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("queued", id="queued"),
        pytest.param("succeeded", id="terminal-success-beats-running-intent"),
        pytest.param("failed", id="terminal-failure-beats-running-intent"),
        pytest.param("cancelled", id="terminal-cancelled"),
        pytest.param("superseded", id="terminal-superseded"),
        pytest.param("running", id="kernel-owned-current-run"),
        pytest.param("interrupted", id="orphan-without-kernel-owner"),
    ],
)
def test_should_show_actual_job_status_when_public_queue_list_reads_durable_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    # Given: A real queue whose scheduling intent is not rewritten after an attempt ends.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        added, _ = store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
        )
        job = str(added["job_id"])
        attempt: str | None = None
        code = "TEST_ONLY_FAILURE" if mode == "failed" else None
        if mode != "queued":
            attempt = store.begin_attempt(
                job, expected_revision=1, client_request_id="run", retry_abandoned=False
            )
            store.claim_cell(
                job, "cell-one", attempt, retry_abandoned=False, abandoned=lambda _old: False
            )
            if mode not in {"running", "interrupted"}:
                store.write_attempt(
                    attempt,
                    {
                        "schema": ATTEMPT_SCHEMA,
                        "attempt_id": attempt,
                        "job_id": job,
                        "status": mode,
                        "error_code": code,
                    },
                )
        with store.runner_authority() if mode == "running" else nullcontext():
            before = {path: path.read_bytes() for path in store.root.rglob("*") if path.is_file()}
            arguments = [
                "queue",
                "list",
                "--repository-root",
                str(fake.root),
                "--state-root",
                str(fake.root / "build/benchmark"),
            ]
            # When: The actual public JSON and plain readers project the same job.
            assert main([*arguments, "--json"]) == 0
            envelope = json.loads(capsys.readouterr().out)
            row = require_object(
                require_array(require_object(envelope["data"], "data")["jobs"], "jobs")[0], "job"
            )
            assert main(arguments) == 0
            lines = capsys.readouterr().out.splitlines()
            after_read = {
                path: path.read_bytes() for path in store.root.rglob("*") if path.is_file()
            }
        # Then: Terminal records win; queued/orphan/live states stay distinct, with no state write.
        expected = mode
        assert row["status"] == expected and row["latest_attempt_id"] == attempt
        assert row["error_code"] == code
        header, job_line = lines
        assert header.startswith("queue=")
        assert f"{job} {row['plan_id']} {expected}" in job_line
        if code is not None:
            assert "error=" + json.dumps(code) in job_line
        assert after_read == before
        if mode == "running":
            assert (store.root / ".runner.lock").read_bytes() == b""
        assert not fake.log.exists()


@pytest.mark.parametrize(
    "mutation", [pytest.param("job", id="wrong-job"), pytest.param("attempt", id="wrong-attempt")]
)
def test_should_refuse_foreign_terminal_identity_when_a_latest_attempt_file_is_present(
    tmp_path: Path, mutation: str
) -> None:
    # Given: A real run request, with one foreign identity planted at its exact terminal path.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(tmp_path / "state")) as store:
        added, _ = store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
        )
        job = str(added["job_id"])
        attempt = store.begin_attempt(
            job, expected_revision=1, client_request_id="run", retry_abandoned=False
        )
        record: JsonObject = {
            "schema": ATTEMPT_SCHEMA,
            "job_id": job,
            "attempt_id": attempt,
            "status": "failed",
        }
        record["job_id" if mutation == "job" else "attempt_id"] = "foreign-identity"
        path = store.attempts_path / f"{attempt}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(canonical_json_bytes(record))
        before = store.queue_path.read_bytes()
        # When: The reader authenticates its exact terminal record.
        with pytest.raises(BenchmarkError) as caught:
            store.job_statuses(store.load_queue())
        # Then: A mismatched record is never trusted or used to claim running/success.
        assert caught.value.code == "BENCH_ATTEMPT_RECORD"
        assert store.queue_path.read_bytes() == before


def test_should_mark_only_latest_serial_run_active_when_older_attempt_is_orphaned(
    tmp_path: Path,
) -> None:
    # Given: Two genuine run requests; only the latest can own the serial runner lock.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(tmp_path / "state")) as store:
        plan = load_plan(fake.root, fake.plan)
        first, _ = store.add_job(plan, expected_revision=0, client_request_id="first-add")
        store.begin_attempt(
            str(first["job_id"]),
            expected_revision=1,
            client_request_id="first-run",
            retry_abandoned=False,
        )
        second, _ = store.add_job(plan, expected_revision=2, client_request_id="second-add")
        attempt = store.begin_attempt(
            str(second["job_id"]),
            expected_revision=3,
            client_request_id="second-run",
            retry_abandoned=True,
        )
        with store.runner_authority():
            before = store.queue_path.read_bytes()
            # When: The projection sees a real live kernel owner, then its exact terminal receipt.
            rows = store.job_statuses(store.load_queue())
            assert [row["status"] for row in rows] == ["interrupted", "running"]
            store.write_attempt(
                attempt,
                {
                    "schema": ATTEMPT_SCHEMA,
                    "attempt_id": attempt,
                    "job_id": second["job_id"],
                    "status": "succeeded",
                },
            )
            completed = store.job_statuses(store.load_queue())
        # Then: Earlier orphan intent never becomes live; terminal outcome beats even a held lock.
        assert [row["status"] for row in completed] == ["interrupted", "succeeded"]
        assert store.queue_path.read_bytes() == before


def test_should_apply_idempotent_pause_when_request_is_retried(tmp_path: Path) -> None:
    # Given: a queued job and one versioned CAS request.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    plan = load_plan(fake.root, fake.plan)
    store.add_job(plan, expected_revision=0, client_request_id="queued")
    # When: pause is applied and retried at its original revision.
    first = control_queue(store, "pause", None, 1, "pause-once")
    second = control_queue(store, "pause", None, 1, "pause-once")
    # Then: only one revision exists and the duplicate reports no new mutation.
    assert first["resulting_revision"] == second["resulting_revision"] == _PAUSED_REVISION
    assert first["changed"] is True and second["changed"] is False
    assert store.load_queue()["paused"] is True
    store.close()


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param("pause", id="pause"),
        pytest.param("resume", id="resume"),
        pytest.param("remove", id="remove"),
        pytest.param("cancel", id="cancel"),
    ],
)
def test_should_reject_stale_controls_when_revision_has_changed(
    tmp_path: Path, operation: str
) -> None:
    # Given: a private queue with one committed job at revision one.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    job, _ = store.add_job(
        load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
    )
    before = store.queue_path.read_bytes()
    # When: a distinct control request supplies stale revision zero.
    with pytest.raises(BenchmarkError, match="revision"):
        control_queue(store, operation, str(job["job_id"]), 0, "stale")
    # Then: scheduling authority remains byte-identical.
    assert store.queue_path.read_bytes() == before
    store.close()


def test_should_tombstone_queued_jobs_when_public_control_is_used(tmp_path: Path) -> None:
    # Given: a fake job queued by the public JSON command.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    job = queue_fake_job(fake, environment, "remove-job")
    # When: the job is removed and the list projection is requested.
    removed = run_benchmark_command(
        benchmark_command(
            fake,
            "queue",
            "remove",
            "--job-id",
            job,
            "--expected-revision",
            "1",
            "--client-request-id",
            "remove",
        ),
        fake.root,
        environment,
    )
    listed = run_benchmark_command(benchmark_command(fake, "queue", "list"), fake.root, environment)
    # Then: removal is a retained tombstone, never deletion of scheduling history.
    assert require_object(removed["data"], "removed")["operation"] == "remove"
    assert require_object(listed["data"], "list")["jobs"] == []
    state = load_json(fake.root / "build/benchmark/queue-state.json", "queue")
    assert require_object(require_array(state["jobs"], "jobs")[0], "job")["removed"] is True
    assert len(require_array(state["requests"], "requests")) == _PAUSED_REVISION
    assert not fake.log.exists()


def test_should_block_next_dispatch_when_queue_is_paused(tmp_path: Path) -> None:
    # Given: one queued job paused at its next CAS revision.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    added, _ = store.add_job(
        load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
    )
    job = str(added["job_id"])
    control_queue(store, "pause", None, 1, "pause")
    # When: dispatch is attempted before and after an explicit resume.
    with pytest.raises(BenchmarkError):
        store.begin_attempt(
            job, expected_revision=2, client_request_id="blocked", retry_abandoned=False
        )
    resumed = control_queue(store, "resume", None, 2, "resume")
    attempt = store.begin_attempt(
        job, expected_revision=3, client_request_id="run", retry_abandoned=False
    )
    # Then: pause creates no running attempt and resume admits the unchanged queued job.
    assert resumed["resulting_revision"] == _RESUMED_REVISION
    assert attempt.startswith("attempt-")
    assert (
        len(require_array(store.load_queue()["requests"], "requests"))
        == _REQUEST_COUNT_AFTER_RESUMED_DISPATCH
    )
    store.close()


def test_should_leave_inflight_work_running_when_pause_is_requested(tmp_path: Path) -> None:
    # Given: an actual fake child blocked after the current attempt claimed its cell.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    job = queue_fake_job(fake, environment, "pause-inflight")
    process = _launch(fake, environment, job)
    wait_for_path(fake.sentinel, process)
    # When: pause is committed while the worker is in flight, then its sentinel is released.
    pause = run_benchmark_command(
        benchmark_command(
            fake,
            "queue",
            "pause",
            "--expected-revision",
            str(queue_revision(fake.root)),
            "--client-request-id",
            "pause-flight",
        ),
        fake.root,
        environment,
    )
    alive_after_pause = process.poll() is None
    fake.sentinel.unlink()
    stdout, stderr = process.communicate(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
    # Then: the current attempt succeeds and the queue remains paused for the next dispatch.
    assert alive_after_pause
    assert process.returncode == 0, stderr.decode()
    assert json.loads(stdout)["status"] == "success"
    assert require_object(pause["data"], "pause")["operation"] == "pause"
    assert load_json(fake.root / "build/benchmark/queue-state.json", "queue")["paused"] is True
    assert complete_bundle(fake.root, job, "cell-two").is_dir()


def test_should_freeze_cancelled_partial_evidence_when_running_job_is_stopped(
    tmp_path: Path,
) -> None:
    # Given: a blocked supervised worker with a running attempt and retained request bytes.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    job = queue_fake_job(fake, environment, "cancel-job")
    process = _launch(fake, environment, job)
    wait_for_path(fake.sentinel, process)
    attempt = queue_cell_attempt(fake.root, job, "cell-two")
    # When: the public cancel control requests descendant cleanup and terminal cancellation.
    cancelled = run_benchmark_command(
        benchmark_command(
            fake,
            "queue",
            "cancel",
            "--job-id",
            job,
            "--expected-revision",
            str(queue_revision(fake.root)),
            "--client-request-id",
            "stop",
        ),
        fake.root,
        environment,
    )
    stdout, stderr = process.communicate(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
    terminal_path = fake.root / f"build/benchmark/attempts/{attempt}.json"
    terminal_bytes = terminal_path.read_bytes()
    terminal = load_json(terminal_path, "cancelled", canonical=True)
    # Then: partial evidence is authenticated, immutable, and never published as a result.
    assert process.returncode == 1, stderr.decode()
    assert json.loads(stdout)["errors"][0]["code"] == "BENCH_JOB_FAILED"
    assert "BENCH_CANCELLED" in json.loads(stdout)["errors"][0]["message"]
    assert require_object(cancelled["data"], "cancel")["operation"] == "cancel"
    assert terminal["status"] == "cancelled"
    records = require_array(terminal["partial_evidence"], "partial evidence")
    assert records and any(
        str(require_object(value, "record")["path"]).endswith("capabilities/worker-response.json")
        for value in records
    )
    for value in records:
        record = require_object(value, "record")
        payload = (fake.root / "build/benchmark" / str(record["path"])).read_bytes()
        assert len(payload) == record["byte_count"]
        assert hashlib.sha256(payload).hexdigest() == record["sha256"]
    assert not list((fake.root / "build/benchmark/results").rglob("manifest.json"))
    assert terminal_path.read_bytes() == terminal_bytes


@pytest.mark.parametrize(
    "operation", [pytest.param("remove", id="remove"), pytest.param("cancel", id="cancel")]
)
def test_should_reject_inapplicable_job_controls_when_state_does_not_match(
    tmp_path: Path, operation: str
) -> None:
    # Given: a queued job, or a claimed job with actual runner authority for remove.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    added, _ = store.add_job(
        load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
    )
    job = str(added["job_id"])
    if operation == "remove":
        attempt = store.begin_attempt(
            job, expected_revision=1, client_request_id="run", retry_abandoned=False
        )
        store.claim_cell(job, "cell-one", attempt, retry_abandoned=False, abandoned=lambda _: False)
    before = store.queue_path.read_bytes()
    # When: cancel names no running attempt, or removal contends with kernel-owned dispatch.
    with (
        store.runner_authority() if operation == "remove" else nullcontext(),
        pytest.raises(BenchmarkError),
    ):
        control_queue(
            store,
            operation,
            job,
            require_integer(store.load_queue()["revision"], 0, (1 << 63) - 1, "revision"),
            "bad-control",
        )
    # Then: the rejected control adds neither scheduling state nor terminal evidence.
    assert store.queue_path.read_bytes() == before
    assert not list(store.attempts_path.glob("*.json"))
    store.close()


def test_should_project_jsonl_events_when_watch_is_requested(tmp_path: Path) -> None:
    # Given: a queued fake job and retained authoritative scheduling bytes.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    queue_fake_job(fake, environment, "watch-job")
    queue_path = fake.root / "build/benchmark/queue-state.json"
    before = queue_path.read_bytes()
    # When: one public JSONL watch snapshot is rendered.
    command = benchmark_command(fake, "watch", "--jsonl")[:-1]
    completed = subprocess.run(
        command,
        cwd=fake.root,
        env=environment,
        capture_output=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    events = [json.loads(line) for line in completed.stdout.splitlines()]
    # Then: versioned disposable events carry no authority and do not mutate the queue.
    assert completed.returncode == 0, completed.stderr.decode()
    assert [event["kind"] for event in events] == ["queue_revised", "readiness_observed"]
    assert all(event["authoritative"] is False for event in events)
    assert [event["sequence"] for event in events] == list(range(len(events)))
    assert queue_path.read_bytes() == before


def test_should_refuse_resource_overlap_when_common_lock_is_held(tmp_path: Path) -> None:
    # Given: the common development lock held by one non-inheritable descriptor.
    with measurement_lock(path=tmp_path / "machine.lock") as first:
        assert first is not None
        # When: a second owner attempts to acquire that exact resource.
        with (
            pytest.raises(BenchmarkError, match="locked"),
            measurement_lock(path=tmp_path / "machine.lock"),
        ):
            pytest.fail("overlapping measurement owner was admitted")
        # Then: the retained identity names one UID-wide candidate, not a selected MEAS value.
        assert first["handle_noninheritable"] is True
        assert first["authority_status"] == "selected_for_development_MEAS_LOCK"


def _launch(fake: FakeRepository, environment: dict[str, str], job: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job,
            "--expected-revision",
            "1",
            "--client-request-id",
            "run-once",
        ),
        cwd=fake.root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
