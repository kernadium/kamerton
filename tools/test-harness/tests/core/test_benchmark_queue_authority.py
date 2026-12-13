"""Host-only singleton, audit, crash, and shared-resource regression controls."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from benchmark_support import (
    LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    benchmark_command,
    command_environment,
    create_fake_repository,
    queue_fake_job,
    queue_revision,
    wait_for_path,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_integer,
    sha256_bytes,
)
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.queue_authority import (
    claim_descriptor,
    machine_lock,
    open_lock_file,
)
from kamerton_benchmark.storage.queue_control import control_queue
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.storage.watch import WatchCursor, watch_events
from kamerton_benchmark.supervision.worker import WorkerClient

pytestmark = pytest.mark.timing

_TIMEOUT = LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS


def _run_unchecked(
    command: list[str], cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, timeout=_TIMEOUT, check=False
    )


def test_should_retain_actor_and_timestamp_when_audited_request_is_retried(tmp_path: Path) -> None:
    # Given: a labelled store and an uncommitted queue intent.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state", actor="analyst.user_1")
    plan = load_plan(fake.root, fake.plan)
    # When: the exact request is committed and retried without changing its actor.
    first, changed = store.add_job(plan, expected_revision=0, client_request_id="audited")
    second, retried = store.add_job(plan, expected_revision=0, client_request_id="audited")
    # Then: the original audit time survives; labels do not authenticate a principal.
    assert changed and not retried
    assert first == second
    assert first["actor"] == "analyst.user_1"
    assert isinstance(first["requested_at_unix_ms"], int)
    assert len(require_array(store.load_queue()["requests"], "requests")) == 1
    store.close()


@pytest.mark.parametrize(
    "invalid_actor",
    [
        pytest.param("", id="empty"),
        pytest.param("a" * 65, id="too-long"),
        pytest.param("invalid/actor", id="slash"),
        pytest.param("invalid actor", id="whitespace"),
    ],
)
def test_should_reject_invalid_actor_when_store_or_recorded_queue_state_is_validated(
    tmp_path: Path, invalid_actor: str
) -> None:
    # Given: a valid repository and an invalid actor label outside [A-Za-z0-9_.-]{1,64}.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    try:
        store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="recorded"
        )
        # When: a store is constructed or a recorded queue request carries the invalid label.
        with pytest.raises(BenchmarkError) as direct_caught:
            FileStore(tmp_path / "other", actor=invalid_actor)
        state = json.loads(store.queue_path.read_bytes())
        state["requests"][0]["actor"] = invalid_actor
        store.queue_path.write_text(
            json.dumps(state, sort_keys=True, separators=(",", ":")), encoding="utf-8"
        )
        with pytest.raises(BenchmarkError) as recorded_caught:
            store.load_queue()
        # Then: both paths refuse with BENCH_ACTOR.
        assert direct_caught.value.code == "BENCH_ACTOR"
        assert recorded_caught.value.code == "BENCH_ACTOR"
    finally:
        store.close()


def test_should_refuse_sequential_duplicate_when_execution_request_is_replayed(
    tmp_path: Path,
) -> None:
    # Given: an already-recorded execution request for a queued job.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    try:
        added, _ = store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
        )
        job = str(added["job_id"])
        store.begin_attempt(
            job, expected_revision=1, client_request_id="run", retry_abandoned=False
        )
        before = store.queue_path.read_bytes()
        # When: the identical request is replayed sequentially with its original CAS revision.
        with pytest.raises(BenchmarkError) as caught:
            store.begin_attempt(
                job, expected_revision=1, client_request_id="run", retry_abandoned=False
            )
        # Then: duplicate refusal precedes stale-CAS handling and leaves the queue unchanged.
        assert caught.value.code == "BENCH_ATTEMPT_DUPLICATE"
        assert store.queue_path.read_bytes() == before
        assert not list(store.attempts_path.glob("*.json"))
    finally:
        store.close()


@pytest.mark.parametrize(
    "state",
    [
        pytest.param("paused", id="paused"),
        pytest.param("removed", id="removed"),
        pytest.param("cancelled", id="cancelled"),
        pytest.param("unknown", id="unknown"),
    ],
)
def test_should_explain_dispatch_refusal_when_job_is_not_runnable(
    tmp_path: Path, state: str
) -> None:
    # Given: a queued job made ineligible through existing public queue controls.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    store = FileStore(tmp_path / "state")
    added, _ = store.add_job(
        load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add"
    )
    job = str(added["job_id"])
    if state == "paused":
        control_queue(store, "pause", None, 1, "pause")
    elif state == "removed":
        control_queue(store, "remove", job, 1, "remove")
    elif state == "cancelled":
        attempt = store.begin_attempt(
            job, expected_revision=1, client_request_id="prior", retry_abandoned=False
        )
        store.claim_cell(job, "cell-one", attempt, retry_abandoned=False, abandoned=lambda _: False)
        control_queue(
            store,
            "cancel",
            job,
            require_integer(store.load_queue()["revision"], 0, (1 << 53) - 1, "revision"),
            "cancel",
        )
    before = store.queue_path.read_bytes()
    codes = {
        "paused": "BENCH_QUEUE_PAUSED",
        "removed": "BENCH_QUEUE_REMOVED",
        "cancelled": "BENCH_QUEUE_CANCELLED",
        "unknown": "BENCH_QUEUE_JOB",
    }
    # When: dispatch names that state with the correct CAS revision.
    with pytest.raises(BenchmarkError) as caught:
        store.begin_attempt(
            "unknown" if state == "unknown" else job,
            expected_revision=require_integer(
                store.load_queue()["revision"], 0, (1 << 53) - 1, "revision"
            ),
            client_request_id="rejected",
            retry_abandoned=False,
        )
    # Then: each refusal is distinguishable and adds no execution mutation.
    assert caught.value.code == codes[state]
    assert store.queue_path.read_bytes() == before
    store.close()


def test_should_refuse_second_runner_when_first_owns_dispatch(tmp_path: Path) -> None:
    # Given: a real fake child blocked under the first runner's kernel authority.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    job = queue_fake_job(fake, environment, "add")
    command = benchmark_command(
        fake, "run", "--job-id", job, "--expected-revision", "1", "--client-request-id", "first"
    )
    first = _popen_piped(command, fake.root, environment)
    try:
        wait_for_path(fake.sentinel, first)
        queue = fake.root / "build/benchmark/queue-state.json"
        before = queue.read_bytes()
        command = benchmark_command(
            fake,
            "run",
            "--job-id",
            job,
            "--expected-revision",
            str(queue_revision(fake.root)),
            "--client-request-id",
            "second",
        )
        # When: a second foreground runner attempts dispatch against the same store.
        second = _run_unchecked(command, fake.root, environment)
        # Then: kernel ownership refuses it before request publication or engine launch.
        assert second.returncode == 1
        assert json.loads(second.stdout)["errors"][0]["code"] == "BENCH_RUNNER_ACTIVE"
        assert queue.read_bytes() == before
    finally:
        fake.sentinel.unlink(missing_ok=True)
        first.communicate(timeout=_TIMEOUT)


def test_should_refuse_dispatch_when_external_owner_holds_machine_lock(tmp_path: Path) -> None:
    # Given: an external owner claims the exact mounted path selected by the fake CLI.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    job = queue_fake_job(fake, environment, "add")
    queue = fake.root / "build/benchmark/queue-state.json"
    before = queue.read_bytes()
    with machine_lock(Path(environment["KAMERTON_BENCHMARK_MACHINE_LOCK"])):
        command = benchmark_command(
            fake,
            "run",
            "--job-id",
            job,
            "--expected-revision",
            "1",
            "--client-request-id",
            "blocked",
        )
        # When: the queue tries to dispatch while that independent resource owner is active.
        result = _run_unchecked(command, fake.root, environment)
        # Then: no request, attempt, or executable invocation is created.
        assert result.returncode == 1
        assert json.loads(result.stdout)["errors"][0]["code"] == "BENCH_MEASUREMENT_LOCK"
        assert queue.read_bytes() == before
        assert not fake.log.exists()


def test_should_expose_interrupted_attempt_when_controller_is_killed(tmp_path: Path) -> None:
    # Given: a fake child running under inherited singleton and machine-lock handles.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    job = queue_fake_job(fake, environment, "add")
    command = benchmark_command(
        fake, "run", "--job-id", job, "--expected-revision", "1", "--client-request-id", "killed"
    )
    process = _popen_piped(command, fake.root, environment)
    wait_for_path(fake.sentinel, process)
    before = (fake.root / "build/benchmark/queue-state.json").read_bytes()
    # When: only the public controller is killed; supervision must finish its child cleanup.
    process.kill()
    process.communicate(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
    store = FileStore(fake.root / "build/benchmark")
    deadline = time.monotonic() + LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
    while store.runner_is_active() and time.monotonic() < deadline:
        time.sleep(0.02)
    # Then: restart observes an interrupted claim, not an automatic rerun or fabricated result.
    assert not store.runner_is_active()
    assert store.queue_path.read_bytes() == before
    assert not list(store.attempts_path.glob("*.json"))
    assert not list(store.results_path.rglob("manifest.json"))

    running = [
        event
        for event in watch_events(store, fake.root, observe_readiness())
        if event["kind"] == "running_attempt"
    ]
    assert len(running) == 1 and running[0]["execution_state"] == "interrupted"
    with machine_lock(Path(environment["KAMERTON_BENCHMARK_MACHINE_LOCK"])):
        pass
    store.close()


def test_should_bound_watch_history_when_identical_snapshots_are_polled() -> None:
    # Given: a disposable snapshot cursor with no retained event history.
    cursor = WatchCursor()
    snapshot: JsonObject = {"kind": "queue_revised", "sequence": 0, "revision": 1}
    # When: an identical fresh snapshot is repeatedly observed.
    first = cursor.changed_events([dict(snapshot)])
    repeated = [cursor.changed_events([dict(snapshot)]) for _ in range(1000)]
    # Then: only the first snapshot is emitted and memory retains one fixed-length digest.
    assert first and not any(repeated)
    assert set(cursor.__dict__) == {"_last_digest", "_sequence"}


def _popen_piped(argv: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _close_process(child: subprocess.Popen[bytes] | None) -> None:
    if child is None:
        return
    if child.poll() is None:
        child.kill()
        child.communicate(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
    for stream in (child.stdout, child.stderr):
        if stream is not None:
            stream.close()


def _assert_lock_held_until_descendant_exits(descendant: int, lock_path: Path) -> None:
    cleanup_deadline = time.monotonic() + LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
    proc_entry = Path(f"/proc/{descendant}")
    while proc_entry.exists() and time.monotonic() < cleanup_deadline:
        try:
            with machine_lock(lock_path):
                if proc_entry.exists():
                    pytest.fail("machine lock was released before descendant cleanup")
                break
        except BenchmarkError as error:
            assert "locked" in str(error)
        time.sleep(0.02)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("same-group", id="same-group"),
        pytest.param("setsid", id="setsid"),
        pytest.param("double-fork", id="double-fork"),
    ],
)
@pytest.mark.parametrize(
    "action",
    [
        pytest.param("cancel", id="cancel"),
        pytest.param("controller-crash", id="controller-crash"),
        pytest.param("worker-crash", id="worker-crash"),
        pytest.param("monitor-crash", id="monitor-crash"),
    ],
)
def test_should_reap_all_descendants_when_running_owner_is_stopped(
    tmp_path: Path,
    mode: str,
    action: str,
) -> None:
    # Given: a blocked fake invocation with an independently recorded TERM-ignoring descendant.
    fake = create_fake_repository(tmp_path, ("cell-two",))
    environment = command_environment(fake, block_second=True)
    pid_file = tmp_path / "descendant.pid"
    environment["FAKE_BENCH_DESCENDANT_MODE"] = mode
    environment["FAKE_BENCH_DESCENDANT_PID"] = str(pid_file)
    job = queue_fake_job(fake, environment, "add")
    command = benchmark_command(
        fake, "run", "--job-id", job, "--expected-revision", "1", "--client-request-id", "active"
    )
    lock_path = Path(environment["KAMERTON_BENCHMARK_MACHINE_LOCK"])
    process = _popen_piped(command, fake.root, environment)
    canceller: subprocess.Popen[bytes] | None = None
    store: FileStore | None = None
    try:
        wait_for_path(fake.sentinel, process)
        descendant = int(pid_file.read_text(encoding="utf-8"))
        assert Path(f"/proc/{descendant}").exists()
        # One observation before the stop is requested: with the descendant alive the lock is held,
        # whatever the timing of the stop, so a fast cleanup cannot leave the test with none.
        with pytest.raises(BenchmarkError, match="locked"), machine_lock(lock_path):
            pytest.fail("machine lock was not held while the descendant was alive")
        # When: public cancellation or controller-only kill requests existing supervision cleanup.
        if action == "controller-crash":
            process.kill()
        elif action in {"worker-crash", "monitor-crash"}:
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()
            assert len(children) == 1
            monitor = int(children[0])
            workers = Path(f"/proc/{monitor}/task/{monitor}/children").read_text().split()
            assert len(workers) == 1
            os.kill(int(workers[0]) if action == "worker-crash" else monitor, signal.SIGKILL)
        else:
            cancel = benchmark_command(
                fake,
                "queue",
                "cancel",
                "--job-id",
                job,
                "--expected-revision",
                str(queue_revision(fake.root)),
                "--client-request-id",
                "cancel",
            )
            canceller = _popen_piped(cancel, fake.root, environment)
        store = FileStore(fake.root / "build/benchmark")
        _assert_lock_held_until_descendant_exits(descendant, lock_path)
        process.communicate(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
        if canceller is not None:
            # The cancel command ran beside the observations, so a fast cleanup cannot hide them.
            cancel_output, _cancel_errors = canceller.communicate(timeout=_TIMEOUT)
            assert canceller.returncode == 0, cancel_output
        deadline = time.monotonic() + LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
        while store.runner_is_active() and time.monotonic() < deadline:
            time.sleep(0.02)
        # Then: no recorded descendant or claimed runner remains, and no partial result exists.
        assert not store.runner_is_active()
        assert not Path(f"/proc/{descendant}").exists()
        assert not list(store.results_path.rglob("manifest.json"))
        with machine_lock(lock_path):
            pass
    finally:
        if store is not None:
            store.close()
        _close_process(canceller)
        _close_process(process)


def test_should_preserve_unrelated_controller_child_when_worker_crashes(tmp_path: Path) -> None:
    # Given: an embedding caller's unrelated child, and one separately supervised worker.
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    bundle = tmp_path / "bundle"
    (bundle / "sample").mkdir(parents=True)
    executable = tmp_path / "fake-executable"
    marker = bundle / "started"
    executable.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nimport time\n"
        f"Path({str(marker)!r}).write_text('ready')\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with (
            pytest.raises(BenchmarkError, match="did not complete cleanly") as close_error,
            WorkerClient(descriptor, sha256_bytes(executable.read_bytes()), bundle) as client,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            pending = executor.submit(client.execute, "sample", 10)
            deadline = time.monotonic() + LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert marker.exists()
            monitor_children = (
                Path(f"/proc/{client._process.pid}/task/{client._process.pid}/children")
                .read_text()
                .split()
            )
            assert len(monitor_children) == 1
            # When: the worker alone receives SIGKILL inside its isolated monitor.
            os.kill(int(monitor_children[0]), signal.SIGKILL)
            with pytest.raises(BenchmarkError):
                pending.result(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
        # Then: cleanup joins this worker's descendants without signalling the foreign child.
        assert close_error.value.code == "BENCH_WORKER_EXIT"
        assert foreign.poll() is None
    finally:
        os.close(descriptor)
        foreign.terminate()
        foreign.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)


def test_should_claim_a_shared_lock_file_when_another_account_owns_it(tmp_path: Path) -> None:
    # Given: a lock file readable and writable by every account, as a shared lock is.
    lock = tmp_path / "shared.lock"
    lock.touch(mode=0o666)
    lock.chmod(0o666)
    # When: it is claimed as a shared file.
    with claim_descriptor(open_lock_file(lock), "TEST_LOCK", shared_file=True) as metadata:
        # Then: the claim is granted although the file is open to other accounts.
        assert metadata.st_mode & 0o077
    # And: without that allowance, the open mode is refused by name.
    with (
        pytest.raises(BenchmarkError, match="ownership, mode"),
        claim_descriptor(open_lock_file(lock), "TEST_LOCK"),
    ):
        pytest.fail("a lock file open to other accounts must be refused")


def test_should_claim_the_lock_once_it_is_released_when_the_claim_waits(tmp_path: Path) -> None:
    # Given: a lock held by one claim.
    lock = tmp_path / "waiting.lock"
    order: list[str] = []

    def wait_then_claim() -> None:
        with claim_descriptor(open_lock_file(lock), "TEST_LOCK", poll_seconds=0.01):
            order.append("second")

    # The pool is entered first so that it is left last, after the first claim is released.
    with ThreadPoolExecutor(1) as pool, claim_descriptor(open_lock_file(lock), "TEST_LOCK"):
        # When: a claim that does not wait is refused, and a second claim that waits is started.
        with (
            pytest.raises(BenchmarkError, match="locked"),
            claim_descriptor(open_lock_file(lock), "TEST_LOCK"),
        ):
            pytest.fail("a held lock must be refused when the claim does not wait")
        waiting = pool.submit(wait_then_claim)
        time.sleep(0.1)
        order.append("first-released")
    # Then: the waiting claim ran only after the first one was released.
    assert waiting.result(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS) is None
    assert order == ["first-released", "second"]


def test_should_create_nothing_when_a_lock_file_that_must_exist_is_missing(tmp_path: Path) -> None:
    # Given: a lock path whose folder does not exist either.
    lock = tmp_path / "missing-folder" / "shared.lock"
    # When: it is opened without permission to create.
    # Then: it is refused, and neither the file nor its folder was created.
    with pytest.raises(FileNotFoundError):
        open_lock_file(lock, create=False)
    assert not lock.parent.exists()


def test_should_try_the_lock_only_when_the_turn_check_allows_it(tmp_path: Path) -> None:
    # Given: a free lock and a turn check that refuses twice before it allows.
    lock = tmp_path / "turn.lock"
    answers = iter([False, False, True])
    asked: list[bool] = []

    def my_turn() -> bool:
        answer = next(answers)
        asked.append(answer)
        return answer

    # When: the claim waits with that check.
    with claim_descriptor(
        open_lock_file(lock), "TEST_LOCK", poll_seconds=0.001, may_attempt=my_turn
    ):
        # Then: it was asked three times and is granted only after the allowing answer.
        assert asked == [False, False, True]


def test_should_refuse_a_turn_check_when_the_claim_has_no_poll_interval(tmp_path: Path) -> None:
    # Given: a claim descriptor opened with a turn check but no poll interval.
    # When: the descriptor is entered.
    # Then: it is refused, because a turn check without a poll interval would spin.
    with (
        pytest.raises(BenchmarkError, match="poll interval"),
        claim_descriptor(
            open_lock_file(tmp_path / "x.lock"), "TEST_LOCK", may_attempt=lambda: True
        ),
    ):
        pytest.fail("not reached")


def test_should_exit_cleanly_on_sigint_when_watch_inherits_ignored_sigint(tmp_path: Path) -> None:
    # Given: a parent process that ignores SIGINT (as POSIX background jobs do) launching watch.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    watch_argv = benchmark_command(fake, "watch", "--jsonl", "--follow")
    parent_program = (
        "import json, signal, subprocess, sys\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "child = subprocess.Popen("
        f"{watch_argv!r}, cwd={str(fake.root)!r}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
        "assert child.stdout is not None and child.stderr is not None\n"
        "first_line = child.stdout.readline()\n"
        "child.send_signal(signal.SIGINT)\n"
        "try:\n"
        f"    exit_code = child.wait(timeout={LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS})\n"
        "except subprocess.TimeoutExpired:\n"
        "    child.kill()\n"
        "    exit_code = child.wait()\n"
        "stderr = child.stderr.read().decode('utf-8', errors='replace')\n"
        "print(json.dumps({'first': bool(first_line), 'exit': exit_code, 'stderr': stderr}))\n"
    )
    # When: the parent reads the first snapshot event and interrupts the watch child.
    completed = subprocess.run(
        [sys.executable, "-c", parent_program],
        cwd=fake.root,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: watch restores SIGINT handling and exits cleanly instead of ignoring SIGINT.
    result = json.loads(completed.stdout)
    assert result == {"first": True, "exit": 0, "stderr": ""}
