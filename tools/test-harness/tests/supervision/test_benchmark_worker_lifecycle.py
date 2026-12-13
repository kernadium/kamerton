"""Worker terminal-state, descendant-cleanup classification, and client pipe ownership."""

from __future__ import annotations

import errno
import io
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import conftest
import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from benchmark_worker_support import _execute_script, _write_executable
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, sha256_bytes
from kamerton_benchmark.supervision import process_supervision, worker, worker_monitor

pytestmark = pytest.mark.timing

_PIPE_CLOSED_EXIT_DELAY_SECONDS = 0.1  # Test fixture separates pipe EOF from process exit.
_ADOPTED_ORPHAN_COUNT = 16 * 16


def test_should_refuse_external_reap_when_supervisor_still_owns_engine_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a planted ECHILD while the supervisor has no retained terminal result.
    process = cast(subprocess.Popen[bytes], SimpleNamespace(pid=2147483646, returncode=None))

    def lost_child(_pid: int, _options: int) -> tuple[int, int, object]:
        raise ChildProcessError("TEST_ONLY root reaped elsewhere")

    monkeypatch.setattr(os, "wait4", lost_child)
    # When: the sole-owner reap path encounters the missing kernel wait authority.
    with pytest.raises(BenchmarkError, match="engine root reaped outside its supervisor") as error:
        process_supervision.reap_process(process, lambda *_args: None)
    # Then: it refuses rather than inventing a successful exit or observed root memory.
    assert error.value.code == "BENCH_DESCENDANT_CLEANUP" and process.returncode is None


@pytest.mark.parametrize(
    "state,expected_live",
    [
        pytest.param(b"Z", False, id="non-waitable-exited-child"),
        pytest.param(b"S", True, id="live-child"),
    ],
)
def test_should_parse_state_when_proc_comm_has_non_ascii_bytes_and_parentheses(
    monkeypatch: pytest.MonkeyPatch, state: bytes, expected_live: bool
) -> None:
    # Given: a synthetic non-waitable PID and arbitrary comm bytes with an embedded ')'.
    pid = 2147483646
    payload = b"2147483646 (child)\xff) " + state + b" 1 1 1"
    monkeypatch.setattr(Path, "read_bytes", lambda _path: payload)
    # When: the existing live-state reader parses the final comm boundary without decoding it.
    observed = process_supervision._alive_descendants({pid})
    # Then: readable exited state is excluded even without waitpid; live state remains refused.
    assert observed == ({pid} if expected_live else set())


@pytest.mark.parametrize(
    "fault,expected_live",
    [
        pytest.param("unreadable", True, id="unreadable-state-is-unknown-live"),
        pytest.param("malformed", True, id="empty-state-is-unknown-live"),
        pytest.param("absent", False, id="missing-process-has-exited"),
        pytest.param("esrch", False, id="esrch-process-has-exited"),
    ],
)
def test_should_fail_closed_when_observed_proc_state_is_unreadable_or_malformed(
    monkeypatch: pytest.MonkeyPatch, fault: str, expected_live: bool
) -> None:
    # Given: one already-observed synthetic PID whose state cannot be established or is gone.
    pid = 2147483646

    def read(_path: Path) -> bytes:
        if fault == "unreadable":
            raise PermissionError("synthetic unreadable proc state")
        if fault == "absent":
            raise FileNotFoundError("synthetic exited process")
        if fault == "esrch":
            raise ProcessLookupError(errno.ESRCH, "No such process")
        return b""

    monkeypatch.setattr(Path, "read_bytes", read)
    # When: the existing state reader checks the process without interpreting a name as state.
    observed = process_supervision._alive_descendants({pid})
    # Then: uncertainty remains live/fail-closed; only explicit absence is treated as gone.
    assert observed == ({pid} if expected_live else set())


@pytest.mark.parametrize(
    "child_state,expected_status,expected_cleanup",
    [
        pytest.param("exited", "succeeded", "no_survivor_observed", id="exited-unreaped-child"),
        pytest.param("live", "failed", "survivors_terminated", id="live-escaped-grandchild"),
    ],
)
def test_should_reap_exited_child_but_refuse_live_descendant_when_root_exits(
    tmp_path: Path, child_state: str, expected_status: str, expected_cleanup: str
) -> None:
    # Given: a successful root leaves either an exited zombie or a live escaped child.
    bundle = tmp_path / "bundle"
    (bundle / "work").mkdir(parents=True)
    pid_file = tmp_path / "child.pid"
    child_body = (
        "    os._exit(0)\n"
        if child_state == "exited"
        else "    os.setsid()\n    os.close(1)\n    os.close(2)\n    time.sleep(30)\n"
    )
    source = (
        "import os,time\nfrom pathlib import Path\npid=os.fork()\nif pid==0:\n"
        + child_body
        + f"Path({os.fspath(pid_file)!r}).write_text(str(pid))\n"
    )
    if child_state == "exited":
        source += (
            "while True:\n"
            "    text=Path(f'/proc/{pid}/stat').read_text()\n"
            "    if text[text.rfind(')')+2:].split()[0]=='Z': break\n"
            "    time.sleep(.001)\n"
        )
    source += "os._exit(0)\n"
    executable = _write_executable(tmp_path / "engine", source)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        # When: the actual isolated worker adopts and joins the root's original process tree.
        with worker.WorkerClient(
            descriptor, sha256_bytes(executable.read_bytes()), bundle
        ) as client:
            client.disable_utilization_for_qualification()
            result = client.execute("work", 10)
    finally:
        os.close(descriptor)
    # Then: dead children are reaped without false refusal; live descendants still fail and stop.
    assert result["status"] == expected_status and result["exit_code"] == 0
    assert result["descendant_cleanup_status"] == "linux_subreaper_procfs_" + expected_cleanup
    assert not Path(f"/proc/{pid_file.read_text(encoding='utf-8')}").exists()


@pytest.mark.parametrize(
    "timeout_ms,expected_status",
    [
        pytest.param(10_000, "succeeded", id="ordinary_exit_after_pipe_eof"),
        pytest.param(10, "timed_out", id="deadline_after_pipe_eof"),
    ],
)
def test_should_wait_for_terminal_outcome_when_engine_closes_both_pipes_before_exit(
    tmp_path: Path, timeout_ms: int, expected_status: str
) -> None:
    # Given: an engine closes its output streams before completing its remaining work.
    source = (
        "import os,time\nos.close(1)\nos.close(2)\n"
        f"time.sleep({_PIPE_CLOSED_EXIT_DELAY_SECONDS!r})\n"
    )
    # When: the actual worker drains EOF under its existing execution deadline.
    result = _execute_script(tmp_path, "closed-pipes", source, timeout_ms=timeout_ms)
    # Then: EOF is not permission to terminate a successful child or evade its deadline.
    assert result["status"] == expected_status
    if expected_status == "succeeded":
        assert result["exit_code"] == 0


def test_should_time_out_and_join_descendant_when_root_exits_with_inherited_pipes_open(
    tmp_path: Path,
) -> None:
    # Given: an ordinary root exits successfully while its child still owns both output pipes.
    bundle = tmp_path / "bundle"
    (bundle / "work").mkdir(parents=True)
    pid_file = tmp_path / "pipe-holder.pid"
    child_source = "import signal; signal.pause()"
    source = (
        "import os,signal,subprocess,sys\nfrom pathlib import Path\n"
        # Ignored dispositions survive exec: the drain's early SIGTERM cannot
        # race cleanup's live snapshot; this pipe holder requires its SIGKILL.
        "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        f"child=subprocess.Popen([sys.executable,'-c',{child_source!r}],start_new_session=True)\n"
        f"Path({os.fspath(pid_file)!r}).write_text(str(child.pid))\n"
        "os._exit(0)\n"
    )
    executable = _write_executable(tmp_path / "engine", source)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        # When: the isolated real worker enforces the original one-second execution deadline.
        with worker.WorkerClient(
            descriptor, sha256_bytes(executable.read_bytes()), bundle
        ) as client:
            client.disable_utilization_for_qualification()
            result = client.execute("work", 1)
    finally:
        os.close(descriptor)
    # Then: root success cannot evade the deadline, and its escaped pipe owner is joined.
    assert result["status"] == "timed_out"
    assert result["exit_code"] == 0
    assert result["descendant_cleanup_status"] == "linux_subreaper_procfs_survivors_terminated"
    assert not Path(f"/proc/{pid_file.read_text(encoding='utf-8')}").exists()


@pytest.mark.parametrize(
    "worker_exit,cleanup,expected_exit",
    [
        pytest.param(0, "no_survivor_observed", 0, id="clean_worker"),
        pytest.param(-9, "survivors_terminated", 1, id="crashed_worker_joined"),
        pytest.param(0, "survivors_terminated", 2, id="successful_worker_left_descendants"),
        pytest.param(-9, "cleanup_failed", 2, id="crashed_worker_cleanup_failed"),
    ],
)
def test_should_distinguish_worker_crash_from_cleanup_failure_when_monitor_joins_descendants(
    monkeypatch: pytest.MonkeyPatch, worker_exit: int, cleanup: str, expected_exit: int
) -> None:
    # Given: a terminal worker and the existing cleanup's independently classified outcome.
    process = cast(
        subprocess.Popen[bytes],
        SimpleNamespace(poll=lambda: worker_exit, returncode=worker_exit),
    )
    monkeypatch.setattr(worker_monitor, "enable_subreaper", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(
        worker_monitor,
        "terminate_descendants",
        lambda *_args, **_kwargs: "linux_subreaper_procfs_" + cleanup,
    )
    # When: the original monitor joins the worker-owned tree without a stop request.
    result = worker_monitor.supervise(-1, "unused", -1, ())
    # Then: a successfully joined crash is still failure, but not failed cleanup.
    assert result == expected_exit


def test_should_close_client_pipes_when_supervisor_cleanup_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an existing client whose supervisor reports an actual cleanup failure.
    client = worker.WorkerClient.__new__(worker.WorkerClient)
    client._input, client._output = io.BytesIO(), io.BytesIO()
    stderr = io.BytesIO()
    client._process = cast(
        subprocess.Popen[bytes], SimpleNamespace(poll=lambda: None, stderr=stderr)
    )
    client._stopped_for_fault = False

    def refuse(*_args: object) -> JsonObject:
        raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", "retained cleanup failure")

    monkeypatch.setattr(client, "_exchange", refuse)
    monkeypatch.setattr(worker, "stop_supervisor", refuse)
    # When: close follows the existing fail-closed supervisor path.
    with pytest.raises(BenchmarkError, match="retained cleanup failure") as refusal:
        client.close()
    # Then: failure remains visible and all three caller-owned pipes are closed.
    assert refusal.value.code == "BENCH_DESCENDANT_CLEANUP"
    assert client._input.closed and client._output.closed and stderr.closed


def test_should_reap_adopted_exits_before_root_finishes_when_many_small_batches_run() -> None:
    # Given: the bounded eight-orphan diagnostic, scaled to sixteen independent small batches.
    script = r'''
import json,os,subprocess,sys,time
from pathlib import Path
from kamerton_benchmark.supervision import process_supervision as owner
owner.enable_subreaper()
spawn = ("import json,os; ids=[]\nfor _ in range(16):\n p=os.fork()\n"
         " if p==0: os._exit(0)\n ids.append(p)\nprint(json.dumps(ids),flush=True)")
child = """
import json,os,subprocess,sys,time
from pathlib import Path
for batch in range(16):
    pids=json.loads(subprocess.check_output([sys.executable,'-c',sys.argv[1]]))
    deadline=time.monotonic()+2
    while True:
        zombies=[]
        for pid in pids:
            try:
                row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if row[0]=='Z': zombies.append(pid)
        if not zombies or time.monotonic()>=deadline: break
        time.sleep(0.01)
    print(json.dumps({'batch':batch,'pids':pids,'zombies':zombies}),flush=True)
    assert not zombies, 'adopted exits accumulated while managed root remained live'
raise SystemExit(7)
"""
process=subprocess.Popen([sys.executable,'-c',child,spawn],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
seen=[]
peak=[0]
def poll(pids): peak[0]=max(peak[0],len(pids))
try:
    observations=owner.ProcessObservations(poll=poll,reaped=lambda pid,usage:seen.append(pid))
    out,err,outcome,tracked=owner.drain_bounded(process,20,process_observations=observations)
finally:
    cleanup=owner.terminate_descendants(
        process,locals().get('tracked',set()),terminate=process.poll() is None)
    process.stdout.close()
    process.stderr.close()
rows=[json.loads(line) for line in out.splitlines()]
spawned={pid for row in rows for pid in row['pids']}
assert outcome=='completed' and cleanup==owner.CLEAN_DESCENDANTS_STATUS, (outcome,cleanup,err)
assert process.returncode==7, (process.returncode,err)
assert len(rows)==16 and len(spawned)==256 and set(seen)==spawned|{process.pid}, (rows,seen,err)
assert peak[0]<=33 and len(tracked)<=1, (peak,tracked)
print(json.dumps({'adopted_exits':len(spawned),'managed_root_exit':process.returncode,
                  'peak_observed_descendants':peak[0]}))
'''
    # When: the genuine existing drain and cleanup own all waits in an isolated subreaper.
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    # Then: every adopted exit is observed before root completion, with its status preserved.
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["adopted_exits"] == _ADOPTED_ORPHAN_COUNT


@pytest.mark.parametrize(
    "state,retained",
    (
        pytest.param("reaped", False, id="observed-adopted-exit"),
        pytest.param("gone", False, id="absent-proc-entry"),
        pytest.param("esrch", False, id="esrch-proc-entry"),
        pytest.param("live-non-child", True, id="not-yet-waitable-descendant"),
        pytest.param("running", True, id="waitable-child-still-running"),
    ),
)
def test_should_prune_only_terminal_tracked_pids_when_the_managed_root_is_excluded(
    monkeypatch: pytest.MonkeyPatch, state: str, retained: bool
) -> None:
    # Given: one tracked exit/live descendant and a separately owned managed root.
    root = 2147483645
    selected = os.getpid() if retained else 2147483646
    tracked = {root, selected}
    calls: list[int] = []
    observed: list[int] = []

    def wait(pid: int, options: int) -> tuple[int, int, resource.struct_rusage]:
        calls.append(pid)
        assert options == os.WNOHANG
        if state not in {"reaped", "running"}:
            raise ChildProcessError("TEST_ONLY not currently waitable")
        return (pid if state == "reaped" else 0), 0, resource.getrusage(resource.RUSAGE_SELF)

    monkeypatch.setattr(os, "wait4", wait)
    if state == "esrch":

        def esrch_stat(_path: Path) -> os.stat_result:
            raise ProcessLookupError(errno.ESRCH, "No such process")

        monkeypatch.setattr(Path, "stat", esrch_stat)
    # When: only targeted nonblocking waits collect adopted children.
    process_supervision._reap_tracked(tracked, root, lambda pid, _usage: observed.append(pid))
    # Then: the root is never waited, and ECHILD alone does not erase live ownership.
    assert calls == [selected] and tracked == ({root, selected} if retained else {root})
    assert observed == ([selected] if state == "reaped" else [])


def test_should_report_crash_when_pipe_eof_precedes_supervisor_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the crashed worker has closed its pipe while its adopter is still reaping children.
    client = worker.WorkerClient.__new__(worker.WorkerClient)
    client._input, client._output = io.BytesIO(), io.BytesIO()
    stderr = io.BytesIO()
    process = SimpleNamespace(poll=lambda: None, returncode=None, stderr=stderr)
    process.wait = lambda **_kwargs: process.returncode
    client._process = cast(subprocess.Popen[bytes], process)
    client._stopped_for_fault = False

    def closed_pipe(_request: JsonObject) -> JsonObject:
        raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker response framing is invalid")

    stopped: list[object] = []

    def join_crashed_worker(actual: object) -> None:
        stopped.append(actual)
        process.returncode = 1

    monkeypatch.setattr(client, "_exchange", closed_pipe)
    monkeypatch.setattr(worker, "stop_supervisor", join_crashed_worker)
    # When: close joins that still-live supervisor after its stop handshake encounters EOF.
    with pytest.raises(BenchmarkError, match="did not complete cleanly") as failure:
        client.close()
    # Then: joining a pre-existing crash cannot relabel it as an intentional timeout/cancellation.
    assert failure.value.code == "BENCH_WORKER_EXIT"
    assert stopped == [process] and client._stopped_for_fault is False
    assert client._input.closed and client._output.closed and stderr.closed


@pytest.mark.parametrize(
    "raise_error",
    [
        pytest.param(False, id="normal-exit"),
        pytest.param(True, id="exception-exit"),
    ],
)
def test_should_restore_subreaper_state_when_test_isolation_exits(raise_error: bool) -> None:
    # Given: Linux subreaper starts disabled in the current test worker.
    assert not conftest._subreaper_enabled()
    # When: a test body enables Linux subreaper inside the isolation context and exits.
    if raise_error:
        with (
            pytest.raises(RuntimeError, match="TEST_ONLY isolation fault"),
            conftest.isolated_subreaper(),
        ):
            process_supervision.enable_subreaper()
            assert conftest._subreaper_enabled()
            raise RuntimeError("TEST_ONLY isolation fault")
    else:
        with conftest.isolated_subreaper():
            process_supervision.enable_subreaper()
            assert conftest._subreaper_enabled()
    # Then: the isolation context clears the subreaper flag so later tests inherit a clean process.
    assert not conftest._subreaper_enabled()
