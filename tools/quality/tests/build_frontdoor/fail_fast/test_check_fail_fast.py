"""Process-level --fail-fast checks through the front door, outside stops, and GPU authority.

Real child shells spawn same-group and escaped-session helpers; no real GPU is needed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kamerton_build import cli, dotnet_stamp, execution, native_rows, shared_tools
from kamerton_build.gpu_authority import DECLARED, FREE, GpuAuthority, GpuPlan
from kamerton_build.gpu_queue import GpuQueue
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import (
    command_supervisor,
    execution_resources,
    fail_fast,
    resource_classification,
)

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository
from tools.quality.tests.build_frontdoor.fail_fast.fail_fast_test_support import (
    EXPECTED_CLI_PIDS,
    EXPECTED_TREE_PIDS,
    INTEGRATED_FRONTDOOR_SCRIPT,
    INTEGRATED_VERIFIER_SCRIPT,
    cleanup_pids,
    component,
    marker_command,
    run_native_rows_bounded,
    running,
    slow_tree_command,
    start_real_cli_fail_fast,
    wait_then_fail_command,
)
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    held_by_other,
    is_free,
    shared_lock,
    wait_until,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

pytestmark = pytest.mark.timing


def _stub_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Registry:
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "environment", lambda **_kwargs: {"PATH": os.environ["PATH"]})
    return registry


@pytest.mark.parametrize(
    ("fail_fast_mode", "expect_downstream"),
    (
        pytest.param(False, True, id="default-runs-downstream"),
        pytest.param(True, False, id="fail-fast-skips-downstream"),
    ),
)
def test_should_stop_queued_rows_only_when_fail_fast_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_fast_mode: bool,
    expect_downstream: bool,
) -> None:
    # Given: One failing row followed by a queued row in the same family and a second family.
    registry = _stub_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 1)
    same_family_marker = tmp_path / "same-family-ran"
    later_family_marker = tmp_path / "later-family-ran"
    shell = str(fixture_executable("sh"))
    selected = [
        component(
            "quality_tools",
            "tools/quality",
            format=((shell, "-c", "exit 1"), marker_command(same_family_marker)),
        ),
        component(
            "canonical_reference",
            "canonical-reference",
            format=(marker_command(later_family_marker),),
        ),
    ]
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-contrast")
    options = execution.NativeOptions("main", fail_fast=fail_fast_mode)
    # When: Selected native rows run with or without --fail-fast.
    passed, commands = native_rows.run_rows(registry, selected, options, {}, logs)
    # Then: Only --fail-fast blocks queued rows; default mode preserves local sweep behavior.
    assert not passed
    assert same_family_marker.exists() is expect_downstream
    assert later_family_marker.exists() is expect_downstream
    if fail_fast_mode:
        summary = native_rows.early_stop_summary(commands)
        assert summary == {
            "stopped_after": "quality_tools:format:0",
            "rows_not_run": 2,
            "summary": "stopped early after quality_tools:format:0; 2 rows not run",
        }


def test_should_terminate_running_gpu_process_tree_and_release_lock_when_fail_fast_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Two parallel workers running a GPU row holding the real authority lock (with same-group
    # and setsid helpers) alongside a failing CPU row, plus queued same-family and GPU families.
    registry = _stub_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=60.0, poll_seconds=POLL_SECONDS)
    pid_file = tmp_path / "gpu-pids"
    escaped_file = tmp_path / "gpu-escaped"
    gpu_followup = tmp_path / "gpu-followup-marker"
    queued_gpu_marker = tmp_path / "queued-gpu-marker"
    slow_gpu = slow_tree_command(pid_file, escaped_file)
    fail_cpu = wait_then_fail_command(pid_file)
    followup_cmd = marker_command(gpu_followup)
    queued_gpu_cmd = marker_command(queued_gpu_marker)
    selected = [
        component("cpp_hip", "src/cpp/hip", test=(slow_gpu, followup_cmd)),
        component("quality_tools", "tools/quality", format=(fail_cpu,)),
        component("mojo", "src/mojo", test=(queued_gpu_cmd,)),
    ]
    plan = GpuPlan(
        authority,
        {
            ("cpp_hip", "test"): {slow_gpu: DECLARED, followup_cmd: DECLARED},
            ("quality_tools", "format"): {fail_cpu: FREE},
            ("mojo", "test"): {queued_gpu_cmd: DECLARED},
        },
    )
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-gpu")
    options = execution.NativeOptions("main", gpu=plan, fail_fast=True)
    # When: The concurrent CPU row fails under --fail-fast while the GPU row holds the lock.
    began = time.monotonic()
    try:
        passed, _commands = run_native_rows_bounded(registry, selected, options, logs)
        # Then: The run fails promptly, all GPU child/escaped PIDs are dead, no queued row ran,
        # and the shared GPU lock and queue are completely free.
        assert not passed
        assert time.monotonic() - began < PATIENCE_SECONDS
        pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        assert len(pids) == EXPECTED_TREE_PIDS
        assert all(not running(pid) for pid in pids)
        assert not gpu_followup.exists()
        assert not queued_gpu_marker.exists()
        assert is_free(lock)
        assert authority.queue.live_holders() == []
        assert authority.queue.status()["waiting"] == []
    finally:
        cleanup_pids(pid_file, escaped_file)


def test_should_cancel_gpu_lock_waiter_without_leaking_ticket_when_sibling_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An external holder occupies the GPU lock; a GPU row queues on it while a concurrent
    # CPU row fails once that waiter is visibly registered in the authority queue.
    registry = _stub_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=60.0, poll_seconds=POLL_SECONDS)
    gpu_marker = tmp_path / "waiter-ran"
    gpu_cmd = marker_command(gpu_marker)
    waiter_seen = tmp_path / "waiter-seen"
    fail_cpu = wait_then_fail_command(waiter_seen)
    selected = [
        component("mojo", "src/mojo", test=(gpu_cmd,)),
        component("quality_tools", "tools/quality", format=(fail_cpu,)),
    ]
    plan = GpuPlan(
        authority,
        {
            ("mojo", "test"): {gpu_cmd: DECLARED},
            ("quality_tools", "format"): {fail_cpu: FREE},
        },
    )
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-waiter")
    options = execution.NativeOptions("main", gpu=plan, fail_fast=True)
    outcome: list[bool] = []
    # When: The external lock stays held until the waiter is queued and the CPU row triggers abort.
    with held_by_other(lock):
        runner = threading.Thread(
            target=lambda: outcome.append(
                native_rows.run_rows(registry, selected, options, {}, logs)[0]
            )
        )
        runner.start()
        wait_until(lambda: len(GpuQueue(lock).status()["waiting"]) == 1)
        waiter_seen.write_text("queued\n", encoding="ascii")
        runner.join(timeout=PATIENCE_SECONDS)
        # Then: The waiting GPU row cancelled before the external holder released, withdrew its
        # queue ticket cleanly, and never launched.
        assert not runner.is_alive()
        assert outcome == [False]
        assert not gpu_marker.exists()
        assert GpuQueue(lock).status()["waiting"] == []
    assert is_free(lock)


def test_should_terminate_running_cpu_process_tree_promptly_when_fail_fast_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Two concurrent CPU rows without a GPU authority (one with same-group + setsid
    # helpers, one failing once live) plus a queued downstream row.
    registry = _stub_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    pid_file = tmp_path / "cpu-pids"
    escaped_file = tmp_path / "cpu-escaped"
    queued_marker = tmp_path / "cpu-queued"
    selected = [
        component(
            "canonical_reference",
            "canonical-reference",
            format=(slow_tree_command(pid_file, escaped_file), marker_command(queued_marker)),
        ),
        component("quality_tools", "tools/quality", format=(wait_then_fail_command(pid_file),)),
    ]
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-cpu")
    options = execution.NativeOptions("main", gpu=None, fail_fast=True)
    # When: The sibling fails under --fail-fast without a GPU authority active.
    began = time.monotonic()
    try:
        passed, _commands = run_native_rows_bounded(registry, selected, options, logs)
        # Then: Teardown finishes promptly (killing trigger()-no-op mutations), all processes of
        # the running CPU row (including setsid helper) are gone, and the queued row never ran.
        assert not passed
        assert time.monotonic() - began < PATIENCE_SECONDS
        pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        assert len(pids) == EXPECTED_TREE_PIDS
        assert all(not running(pid) for pid in pids)
        assert not queued_marker.exists()
    finally:
        cleanup_pids(pid_file, escaped_file)


@pytest.mark.parametrize(
    "stop_signal",
    (
        pytest.param(signal.SIGTERM, id="sigterm-wrapper-timeout"),
        pytest.param(signal.SIGINT, id="sigint-ctrl-c"),
    ),
)
def test_should_reap_integrated_verifier_and_row_trees_when_process_group_stops(
    tmp_path: Path, stop_signal: signal.Signals
) -> None:
    # Given: A real front-door process running integrated --fail-fast verification without a GPU
    # authority (emulating whole-lock wrapper timeout / Ctrl-C), holding a private lock while a
    # supervised child row spawns same-group + SIGTERM-ignoring setsid descendants.
    lock, verifier_pid_file = shared_lock(tmp_path), tmp_path / "verifier-pid"
    pid_file, escaped_file = tmp_path / "row-pids", tmp_path / "row-escaped"
    slow_row = slow_tree_command(pid_file, escaped_file, ignore_term_escaped=True)
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONDONTWRITEBYTECODE": "1",
        "KAMERTON_LANES_LOCK": str(tmp_path / "wrapper.lanes"),
    }
    wrapper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            INTEGRATED_FRONTDOOR_SCRIPT,
            command_supervisor.source_paths(),
            str(lock),
            INTEGRATED_VERIFIER_SCRIPT,
            str(verifier_pid_file),
            str(tmp_path / "logs"),
            *slow_row,
        ],
        cwd=tmp_path,
        env=env,
        start_new_session=True,
    )
    # When: The whole process tree is live and an outside signal stops the wrapper's process group.
    try:
        wait_until(lambda: pid_file.exists() and pid_file.stat().st_size > 0)
        row_pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        verifier_pid = int(verifier_pid_file.read_text(encoding="ascii"))
        assert len(row_pids) == EXPECTED_TREE_PIDS
        assert not is_free(lock)
        began = time.monotonic()
        os.killpg(wrapper.pid, stop_signal)
        wrapper.wait(timeout=PATIENCE_SECONDS)
        # Then: Wrapper exited promptly, lock is free, and every verifier and row descendant died.
        assert time.monotonic() - began < PATIENCE_SECONDS
        assert is_free(lock)
        assert not running(verifier_pid)
        assert all(not running(pid) for pid in row_pids)
    finally:
        if wrapper.poll() is None:
            os.killpg(wrapper.pid, signal.SIGKILL)
            wrapper.wait(timeout=PATIENCE_SECONDS)
        cleanup_pids(pid_file, escaped_file)
        if verifier_pid_file.exists():
            cleanup_pids(verifier_pid_file)


def test_should_reap_descendants_when_supervisor_parent_dies_abruptly(tmp_path: Path) -> None:
    # Given: An intermediate parent launches command_supervisor with PR_SET_PDEATHSIG protecting a
    # slow row that spawns same-group + setsid helpers, then dies abruptly from SIGKILL.
    pid_file = tmp_path / "pdeath-pids"
    escaped_file = tmp_path / "pdeath-escaped"
    sup_pid_file = tmp_path / "sup-pid"
    slow_row = slow_tree_command(pid_file, escaped_file, ignore_term_escaped=True)
    parent_script = (
        "import os, pathlib, subprocess, sys, time; "
        "sys.path[:0] = sys.argv[1].split(os.pathsep); "
        "from kamerton_quality import command_supervisor; "
        "env = {**os.environ, command_supervisor._PARENT_PID_ENV: str(os.getpid())}; "
        "p = subprocess.Popen([sys.executable, '-c', command_supervisor.BOOTSTRAP, sys.argv[1], "
        "'60', '-1', *sys.argv[3:]], env=env, start_new_session=True); "
        "pathlib.Path(sys.argv[2]).write_text(str(p.pid), encoding='ascii'); "
        "time.sleep(60)"
    )
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            parent_script,
            command_supervisor.source_paths(),
            str(sup_pid_file),
            *slow_row,
        ],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"},
        start_new_session=True,
    )
    # When: The parent is killed with SIGKILL (no signal handler can run in the parent).
    try:
        wait_until(lambda: pid_file.exists() and pid_file.stat().st_size > 0)
        row_pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        sup_pid = int(sup_pid_file.read_text(encoding="ascii"))
        assert len(row_pids) == EXPECTED_TREE_PIDS
        began = time.monotonic()
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=PATIENCE_SECONDS)
        wait_until(lambda: not running(sup_pid) and all(not running(pid) for pid in row_pids))
        # Then: PR_SET_PDEATHSIG caused command_supervisor to stop every descendant cleanly.
        assert time.monotonic() - began < PATIENCE_SECONDS
        assert not running(sup_pid)
        assert all(not running(pid) for pid in row_pids)
    finally:
        if parent.poll() is None:
            os.kill(parent.pid, signal.SIGKILL)
            parent.wait(timeout=PATIENCE_SECONDS)
        cleanup_pids(pid_file, escaped_file)
        if sup_pid_file.exists():
            cleanup_pids(sup_pid_file)


def test_should_call_dotnet_stamp_after_row_when_dotnet_build_stops_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A running dotnet_educational:build row alongside a failing CPU row and a queued second
    # dotnet build row under --fail-fast.
    registry = _stub_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    pid_file = tmp_path / "dn-pids"
    escaped_file = tmp_path / "dn-escaped"
    stamped: list[tuple[str, str, int, int]] = []
    monkeypatch.setattr(
        dotnet_stamp,
        "after_row",
        lambda _root, row, code: stamped.append(
            (row.component.component_id, row.gate, row.index, code)
        ),
    )
    selected = [
        component(
            "dotnet_educational",
            "src/dotnet",
            build=(
                slow_tree_command(pid_file, escaped_file),
                marker_command(tmp_path / "dn-second"),
            ),
        ),
        component("quality_tools", "tools/quality", format=(wait_then_fail_command(pid_file),)),
    ]
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-dn-stamp")
    options = execution.NativeOptions("main", gpu=None, fail_fast=True)
    # When: The sibling fails while the first .NET build row is running.
    try:
        passed, _commands = run_native_rows_bounded(registry, selected, options, logs)
        # Then: The stopped-in-flight .NET build row still notifies dotnet_stamp.after_row with
        # its non-zero exit so stale build stamps are invalidated; the unrun build row does not.
        assert not passed
        dotnet_calls = [item for item in stamped if item[0] == "dotnet_educational"]
        assert len(dotnet_calls) == 1
        assert dotnet_calls[0][:3] == ("dotnet_educational", "build", 0)
        assert dotnet_calls[0][3] != 0
    finally:
        cleanup_pids(pid_file, escaped_file)


def _ready_integrated_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", tmp_path.resolve())
    monkeypatch.delenv("KAMERTON_GPU_AUTHORITY", raising=False)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: {})


@pytest.mark.parametrize(
    ("mode_args", "fail_fast_mode"),
    (
        pytest.param(["--changed", "--development-output", "build/dev"], True, id="changed-ff"),
        pytest.param(["--changed", "--development-output", "build/dev"], False, id="changed-plain"),
        pytest.param(["--full", "--release-output", "build/rel"], True, id="full-ff"),
    ),
)
def test_should_forward_fail_fast_to_integrated_verifier_when_requested_on_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode_args: list[str],
    fail_fast_mode: bool,
) -> None:
    # Given: A rooted fixture checkout with the quality host selected and verification captured.
    _ready_integrated_host(tmp_path, monkeypatch)
    captured: list[list[str]] = []
    interrupt_active: list[bool] = []
    real_interrupt = native_rows.ending_commands_on_interrupt

    def spy_interrupt(active: bool) -> object:
        interrupt_active.append(active)
        return real_interrupt(active)

    monkeypatch.setattr(native_rows, "ending_commands_on_interrupt", spy_interrupt)

    def fake_verify(_root: Path, argv: list[str], *, supervised: bool = False) -> int:
        assert supervised is fail_fast_mode
        captured.append(argv)
        return 0

    monkeypatch.setattr(execution, "run_verification", fake_verify)
    argv = [
        "check",
        *mode_args,
        "--comparison-ref",
        "main",
        *(["--fail-fast"] if fail_fast_mode else []),
        "--repository-root",
        str(tmp_path),
        "--json",
    ]
    # When: Public ./kamerton check dispatches integrated verification.
    code = cli.main(argv)
    envelope = json.loads(capsys.readouterr().out)
    # Then: --fail-fast is forwarded and activates interrupt supervision without GPU authority.
    assert code == 0 and envelope["status"] == "success"
    assert len(captured) == 1
    assert captured[0][:4] == [sys.executable, "-m", "kamerton_quality", "verify-languages"]
    assert ("--fail-fast" in captured[0]) is fail_fast_mode
    assert interrupt_active == [fail_fast_mode]


def test_should_terminate_integrated_tree_on_sigterm_when_real_cli_runs_fail_fast_without_gpu(
    tmp_path: Path,
) -> None:
    # Given: A real cli.main --changed --fail-fast process without GPU authority supervising
    # a SIGTERM-ignoring child and its grandchild.
    repository(tmp_path)
    pid_file = tmp_path / "cli-child-pids"
    with start_real_cli_fail_fast(tmp_path, pid_file) as proc:
        try:
            wait_until(
                lambda: pid_file.exists() and len(pid_file.read_text().split()) == EXPECTED_CLI_PIDS
            )
            pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
            assert all(running(pid) for pid in pids)
            # When: SIGTERM stops the real front-door cli.main process.
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=PATIENCE_SECONDS)
            # Then: cli._integrated_check's fail-fast supervision traps SIGTERM and reaps the tree
            # before cli.main exits (not via uncaught -SIGTERM leaving live children behind).
            assert proc.returncode == native_rows.SIGNAL_EXIT_BASE + signal.SIGTERM
            assert not any(running(pid) for pid in pids)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=PATIENCE_SECONDS)
            cleanup_pids(pid_file)


def test_should_surface_early_stop_summary_when_frontdoor_checks_fail_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: An integrated verification that writes a stopped-early report.json under --fail-fast.
    _ready_integrated_host(tmp_path, monkeypatch)
    report_dir = tmp_path / "build/dev"
    expected_summary = "stopped early after quick_global:format; 6 rows not run"

    def fake_verify(_root: Path, _argv: list[str], *, supervised: bool = False) -> int:
        assert supervised is True
        report_dir.mkdir(parents=True, exist_ok=True)
        early = fail_fast.early_stop_document("quick_global:format", 6)
        (report_dir / "report.json").write_text(
            json.dumps({"status": "failed", "stopped_early": True, "fail_fast": early}),
            encoding="utf-8",
        )
        return 1

    monkeypatch.setattr(execution, "run_verification", fake_verify)
    # When: Public ./kamerton check --changed --fail-fast --json fails early.
    code = cli.main(
        [
            "check",
            "--changed",
            "--development-output",
            str(report_dir),
            "--comparison-ref",
            "main",
            "--fail-fast",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: Both the JSON envelope data and error message carry the exact early-stop summary.
    assert code == 1 and envelope["status"] == "failed"
    assert envelope["data"]["stopped_early"] is True
    assert envelope["data"]["summary"] == expected_summary
    assert expected_summary in envelope["errors"][0]["message"]


def test_should_document_fail_fast_and_forward_options_when_check_cli_is_invoked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: A rooted checkout with native dispatch captured.
    repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", tmp_path.resolve())
    monkeypatch.delenv("KAMERTON_GPU_AUTHORITY", raising=False)
    seen: list[execution.NativeOptions] = []

    def fake_native(
        _registry: Registry,
        _rows: object,
        _verb: str,
        _route: str | None,
        options: execution.NativeOptions | None = None,
    ) -> dict[str, object]:
        assert options is not None
        seen.append(options)
        raise BuildError("captured failure", 1)

    monkeypatch.setattr(execution, "native", fake_native)
    # When: Structured help is requested and scoped check runs with and without --fail-fast.
    assert cli.main(["check", "--json", "--help"]) == 0
    help_text = json.loads(capsys.readouterr().out)["data"]["help"]
    base = [
        "check",
        "--engine",
        "rust_educational",
        "--comparison-ref",
        "main",
        "--repository-root",
        str(tmp_path),
        "--json",
    ]
    assert cli.main(base) == 1
    capsys.readouterr()
    assert cli.main([*base, "--fail-fast"]) == 1
    capsys.readouterr()
    # Then: --fail-fast is exposed in check help and wired accurately into NativeOptions.
    assert "--fail-fast" in help_text
    assert [opt.fail_fast for opt in seen] == [False, True]
